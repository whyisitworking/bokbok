# Releasing

For the owner. The Rust library, the Swift package and the two Android packages share one version and one Git tag. The
Swift library is built on your Mac, the Android packages on GitHub.

## Once

Set four secrets in this repository, under Settings > Secrets and variables > Actions. Never write them into a file.
Also switch on private vulnerability reporting under Settings > Advanced Security, which `SECURITY.md` sends people to.

| Secret | Contents |
|---|---|
| `MAVEN_CENTRAL_USERNAME`, `MAVEN_CENTRAL_PASSWORD` | A [user token](https://central.sonatype.org/publish/generate-portal-token/) of the Central Portal, not your login |
| `SIGNING_KEY` | The output of `gpg --armor --export-secret-keys <key>` |
| `SIGNING_KEY_PASSWORD` | The passphrase of that key |

## Each release

The Mac needs macOS 26 or later and a GPU with Metal 4, which the tests of the GPU ask for. It needs Xcode with an
iPhone simulator, a JDK, and the Android SDK with NDK 29.0.14206865 and CMake 3.22.1. It also needs rustup, which installs the version of
Rust in `rust-toolchain.toml`, with the targets `aarch64-linux-android`, `aarch64-apple-ios`,
`aarch64-apple-ios-sim` and `aarch64-apple-darwin`.

First change the version in `Cargo.toml` (and run Cargo, which updates `Cargo.lock`), then wherever `scripts/check-copies.sh` finds the old one, and commit that. The script also finds what is
left to change after an edit of `scripts/models.txt` or `rust-toolchain.toml`.

1. **Build and test,** with all changes committed and all nine model files in `models`, where
   `scripts/fetch-models.sh` puts them:

   ```bash
   scripts/release.sh <version>
   ```

   It writes the checksum of the Swift library into `Package.swift`. Running it again makes another library with another
   checksum, so from here on keep the one in `dist`.
   It also needs the five files of Chatterbox, and downloads them if they are missing. It stops at once while
   `scripts/models.txt` names a revision of zeros for Chatterbox Turbo, which has not been uploaded yet. One test needs
   `models/chatterbox_nano_clone_golden.ktw` besides, which [you make](../reference/chatterbox/README.md).
   `scripts/check-downloads.sh`, which it runs as the workflow does, asks Hugging Face for every file at the address that
   the packages will use. So upload the files, and enter their revision, before this step.
2. **Test on Android and try the files as a customer would.** All but the second line need a running emulator, the
   oldest and the newest Android in turn for the first. If a phone is connected too, `ANDROID_SERIAL` keeps the tests
   off it:

   ```bash
   (cd android && ANDROID_SERIAL=emulator-5554 ./gradlew connectedDebugAndroidTest)
   tests/customer/swift/run.sh
   ANDROID_SERIAL=emulator-5554 tests/customer/android/run.sh
   ```

3. **Commit `Package.swift`** and bring it to main. There, make sure that main has what step 1 tested, and go back to
   step 1 if it has not. The first command must pass, and the second, with the commit that step 1 ran on, may show only
   the lines that the script wrote into `Package.swift`:

   ```bash
   scripts/library-sources.sh --check
   git diff <commit> -- swift/Sources Package.swift
   ```

   Then push. Until the release is out, push nothing else to main except a correction that the release needs.
4. **Draft a release** on GitHub, on that commit, with the new tag `<version>`. Attach `dist/CBokbok.xcframework.zip` and
   nothing else. Press Save draft, not Publish. If there is a draft from an earlier attempt, replace its file and make
   sure that it names the new commit.
5. **Rehearse:** Actions > Release > Run workflow, on main, with the version and the box "Dry run: publish
   nothing" ticked. It builds, checks and signs everything and tries the secrets, but uploads nothing to Maven Central.
   Users get the Android packages that GitHub builds, not those from your Mac, so test them too: delete `dist/maven`,
   unpack the run's artifact `maven` into a new one, and repeat the last line of step 2.
6. **Release:** the same without the tick. It uploads the Android packages, waits until Maven Central accepts them, and
   then publishes the draft, which makes the tag. The Swift package is now public.
7. **Compare the two runs.** The step "Build and check" ends with the SHA-256 of both packages. They should be those of
   the rehearsal, since the same commit in the same folder gives the same files. If they differ, GitHub's machines have
   changed in between: test the artifact `maven` of this run as in step 5, and go on only if that passes. Otherwise drop
   the deployment, and release the correction as the next version. The sums from your Mac always differ, because one of
   the libraries depends on the folder it is built in.
8. **Publish the Android packages** at <https://central.sonatype.com/publishing/deployments>. This cannot be undone.
9. **Try the real addresses.** The scripts of step 2 use local files, so make a new app for each platform with the lines
   from the [app guide](apps.md). Maven Central can take a while to show new packages.

## If the workflow fails

- **"Android packages", after its upload began:** first drop the deployment at
  <https://central.sonatype.com/publishing/deployments>, then choose "Re-run failed jobs". While an earlier deployment of
  the same version waits there, the workflow refuses to upload another.
- **"GitHub release" only:** drop nothing, and choose "Re-run failed jobs".
- **Anything before the upload:** nothing was uploaded. Correct the cause and choose "Re-run failed jobs".

A re-run uses the same commit. If the correction needs a new one, start a new run instead, after the
checks of step 3.
