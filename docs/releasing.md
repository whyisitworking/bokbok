# Releasing

For the owner. The Rust library, the Swift package and the two Android packages share one version and one Git tag. The Swift
library is built on your Mac, the Android packages on GitHub.

## Once

Set four secrets in this repository, under Settings > Secrets and variables > Actions. Never write them into a file.

| Secret | Contents |
|---|---|
| `MAVEN_CENTRAL_USERNAME`, `MAVEN_CENTRAL_PASSWORD` | A [user token](https://central.sonatype.org/publish/generate-portal-token/) of the Central Portal, not your login |
| `SIGNING_KEY` | The output of `gpg --armor --export-secret-keys <key>` |
| `SIGNING_KEY_PASSWORD` | The passphrase of that key |

## Each release

These steps are for 0.1.0. For another version, first change it in `rust/Cargo.toml` (and run Cargo, which updates
`Cargo.lock`), in `android/build.gradle.kts` and in the documentation, and commit that. If the models have moved to another
revision, also correct the link to it in [the app guide](apps.md#downloading).

1. **Build and test,** with all changes committed and all five model files in `engine/models`:

   ```bash
   scripts/release.sh 0.1.0
   ```

   It writes the checksum of the Swift library into `Package.swift`. Running it again makes another library with another
   checksum, so from here on keep the one in `dist`.
2. **Try the files as a customer would.** The second line needs a running emulator:

   ```bash
   tests/customer/swift/run.sh
   ANDROID_SERIAL=emulator-5554 tests/customer/android/run.sh
   ```

3. **Commit `Package.swift`** and bring it to main. There, run `scripts/library-sources.sh --check`. If it fails, main has
   other sources than the library was built from: go back to step 1. Then push. From now until the release is out, change
   nothing in `.github/workflows` on main.
4. **Draft a release** on GitHub, on that commit, with the new tag `0.1.0`. Attach `dist/CKittenOxide.xcframework.zip` and
   nothing else. Press Save draft, not Publish.
5. **Rehearse:** Actions > Release > Run workflow, on main, with the version `0.1.0` and the box "Dry run: publish
   nothing" ticked. It builds, checks and signs everything and tries the secrets, but uploads nothing to Maven Central.
   To test its Android packages, unpack its artifact `maven` into an empty `dist/maven` and repeat the second line of
   step 2.
6. **Release:** the same without the tick. It uploads the Android packages, waits until Maven Central accepts them, and
   then publishes the draft, which makes the tag. The Swift package is now public.
7. **Publish the Android packages** at <https://central.sonatype.com/publishing/deployments>. This cannot be undone.
8. **Try the real addresses.** The scripts of step 2 use local files, so make a new app for each platform with the lines from
   the [app guide](apps.md). Maven Central can take a while to show new packages.

## If the workflow fails

- **"Android packages", after its upload began:** first drop the deployment at
  <https://central.sonatype.com/publishing/deployments>, then choose "Re-run failed jobs". While an earlier deployment of
  the same version waits there, the workflow refuses to upload another.
- **"GitHub release" only:** drop nothing, and choose "Re-run failed jobs".
- **Anything before the upload:** nothing was uploaded. Correct the cause and choose "Re-run failed jobs".

A re-run uses the same commit. If the correction needs a new one, start a new run instead, and begin again at step 1 if
`scripts/library-sources.sh --check` fails.
