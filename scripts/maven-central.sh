#!/bin/sh
# Asks Maven Central's Portal, for .github/workflows/release.yml, and changes nothing there. Needs the user token in
# MAVEN_CENTRAL_USERNAME and MAVEN_CENTRAL_PASSWORD, and jq.
#   maven-central.sh free <version>           fails if the token is refused, if either package is published already, or if
#                                             an earlier upload of this version is there and was not rejected
#   maven-central.sh wait <deployment id>     waits until the upload has been checked, and fails if it was rejected
# https://central.sonatype.org/publish/publish-portal-api/ and https://central.sonatype.com/api-doc
set -eu
portal=https://central.sonatype.com
deployments=$portal/publishing/deployments

fail() {
    echo "error: $*" >&2
    exit 1
}

[ $# -eq 2 ] && [ -n "$2" ] || { echo "usage: $0 free <version> | wait <deployment id>" >&2; exit 2; }
[ -n "${MAVEN_CENTRAL_USERNAME-}" ] && [ -n "${MAVEN_CENTRAL_PASSWORD-}" ] ||
    fail "MAVEN_CENTRAL_USERNAME and MAVEN_CENTRAL_PASSWORD are not both set"

token=$(printf '%s:%s' "$MAVEN_CENTRAL_USERNAME" "$MAVEN_CENTRAL_PASSWORD" | base64 | tr -d '\n')
# ask <curl's arguments>: the token goes through a pipe, since every program can see the arguments of the others.
ask() {
    printf 'header = "Authorization: Bearer %s"\n' "$token" |
        curl --config - --silent --show-error --fail --max-time 60 "$@"
}
refused() {
    fail "Maven Central does not answer as it should. 400, 401 or 403 mean that the token is wrong or has expired, and 404
that it is not for io.github.whyisitworking. Make a new one at $portal/account and set both secrets"
}

case $1 in
    free)
        for name in kitten-oxide kitten-oxide-download; do
            answer=$(ask --retry 3 \
                "$portal/api/v1/publisher/published?namespace=io.github.whyisitworking&name=$name&version=$2") || refused
            published=$(printf '%s' "$answer" | jq -r .published) || published=
            case $published in
                false) ;;
                true) fail "$name $2 is on Maven Central already, and can never be changed. Take a new version" ;;
                *) fail "Maven Central gave an answer that this script does not know: $answer" ;;
            esac
        done
        # The newest hundred uploads of the namespace, which other projects use too. An upload that is still being checked
        # may not say yet what is in it; then its name counts, which the Gradle plugin makes from group and version.
        answer=$(ask --retry 3 "$portal/api/v1/publisher/deployments?namespace=io.github.whyisitworking&size=100") || refused
        earlier=$(printf '%s' "$answer" | jq -rn --arg version "$2" '
            input | ["kitten-oxide", "kitten-oxide-download"] as $ours
            | (.deployments | if type == "array" then .[] else error("no list of deployments") end)
            | select(.deploymentState != "FAILED")
            | [(.deploymentComponents // [])[].purl | strings | split("?")[0]] as $purls
            | select(if $purls == [] then .deploymentName == "io.github.whyisitworking-" + $version
                else any($purls[]; . as $purl | any($ours[]; $purl == "pkg:maven/io.github.whyisitworking/\(.)@\($version)")) end)
            | "\(.deploymentId) (\(.deploymentState))"') ||
            fail "Maven Central gave an answer that this script does not know: $answer"
        [ -z "$earlier" ] || fail "Maven Central has an upload of $2 already: $earlier
If the job \"Android packages\" failed after that upload, drop it at $deployments and re-run the failed jobs.
If only \"GitHub release\" failed, drop nothing, and re-run the failed jobs of that run"
        echo "Maven Central accepts the token, and version $2 is still free."
        ;;
    wait)
        tries=0
        state=unknown
        while [ "$tries" -lt 180 ]; do # half an hour
            # One failed request does not matter. If all fail, the time runs out.
            if answer=$(ask --request POST "$portal/api/v1/publisher/status?id=$2"); then
                now=$(printf '%s' "$answer" | jq -r .deploymentState) || now=unknown
                [ "$now" = "$state" ] || echo "Maven Central: $now"
                state=$now
            fi
            case $state in
                VALIDATED|PUBLISHING|PUBLISHED) exit 0 ;;
                FAILED)
                    printf '%s' "$answer" | jq .errors >&2 || true
                    fail "Maven Central rejected the upload, for the reasons above. Drop it at $deployments and correct
the cause. If that needs no commit, re-run the failed jobs; otherwise start a new run"
                    ;;
            esac
            tries=$((tries + 1))
            sleep "${POLL_SECONDS:-10}"
        done
        fail "after half an hour, the upload $2 is not checked (last answer: $state). Look at it at $deployments. Drop
it there as soon as it can be dropped, then re-run the failed jobs"
        ;;
    *) fail "unknown command $1" ;;
esac
