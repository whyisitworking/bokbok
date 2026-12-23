#!/bin/sh
# Asks Maven Central's Portal, for .github/workflows/release.yml, and changes nothing there. Needs the user token in
# MAVEN_CENTRAL_USERNAME and MAVEN_CENTRAL_PASSWORD, and jq.
#   maven-central.sh unpublished <version>    fails if the token is refused, or either package is published already
#   maven-central.sh wait <deployment id>     waits until the upload has been checked, and fails if it was rejected
# https://central.sonatype.org/publish/publish-portal-api/
set -eu
portal=https://central.sonatype.com
deployments=$portal/publishing/deployments

fail() {
    echo "error: $*" >&2
    exit 1
}

[ $# -eq 2 ] && [ -n "$2" ] || { echo "usage: $0 unpublished <version> | wait <deployment id>" >&2; exit 2; }
[ -n "${MAVEN_CENTRAL_USERNAME-}" ] && [ -n "${MAVEN_CENTRAL_PASSWORD-}" ] ||
    fail "MAVEN_CENTRAL_USERNAME and MAVEN_CENTRAL_PASSWORD are not both set"

token=$(printf '%s:%s' "$MAVEN_CENTRAL_USERNAME" "$MAVEN_CENTRAL_PASSWORD" | base64 | tr -d '\n')
# ask <curl's arguments>: the token goes through a pipe, since every program can see the arguments of the others.
ask() {
    printf 'header = "Authorization: Bearer %s"\n' "$token" |
        curl --config - --silent --show-error --fail --max-time 60 "$@"
}

case $1 in
    unpublished)
        for name in kitten-oxide kitten-oxide-download; do
            answer=$(ask --retry 3 \
                "$portal/api/v1/publisher/published?namespace=io.github.whyisitworking&name=$name&version=$2") ||
                fail "Maven Central does not answer. If it says 401, the token is wrong or has expired: make a new one at
$portal/account and set both secrets"
            published=$(printf '%s' "$answer" | jq -r .published) || published=
            case $published in
                false) ;;
                true) fail "$name $2 is on Maven Central already, and can never be changed. Take a new version" ;;
                *) fail "Maven Central gave an answer that this script does not know: $answer" ;;
            esac
        done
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
                    fail "Maven Central rejected the upload, for the reasons above. Drop it at $deployments, correct the
cause, and run the workflow again"
                    ;;
            esac
            tries=$((tries + 1))
            sleep "${POLL_SECONDS:-10}"
        done
        fail "after half an hour, the upload $2 is not checked (last answer: $state). Look at it at $deployments. Drop it
there before you run this again, or there will be two"
        ;;
    *) fail "unknown command $1" ;;
esac
