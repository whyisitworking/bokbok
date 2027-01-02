# Bokbok on Google Play

Published from the **Zero Alpha** developer account as `io.github.whyisitworking.bokbok.app`. The ID can never change after
the first upload. Listing, notes and pictures are in this folder; `graphics/store_gen.py` draws the pictures.

## Before the first upload

1. **Reports.** Google Play asks that people can report harmful speech
   [without leaving the app](https://support.google.com/googleplay/android-developer/answer/13985936?hl=en). They go to
   Firestore in the project `zero-alpha-play`, collection `bokbok-reports`, and are read in its console. Look there regularly.
2. **The library has to be on Maven Central** in the version of `gradle/libs.versions.toml`. Build without `bokbokMaven`.
3. **The upload key.** Made once; keep a copy of the file and the password elsewhere:

   ```bash
   keytool -genkeypair -v -keystore ~/android/keystores/bokbok-upload.jks -alias upload -keyalg RSA -keysize 4096 -validity 10000
   ```

   Then in `~/.gradle/gradle.properties`, never in the repository:

   ```properties
   BOKBOK_UPLOAD_STORE_FILE=/Users/<you>/android/keystores/bokbok-upload.jks
   BOKBOK_UPLOAD_STORE_PASSWORD=
   BOKBOK_UPLOAD_KEY_ALIAS=upload
   BOKBOK_UPLOAD_KEY_PASSWORD=
   ```
4. **The privacy policy** is `privacy-policy.html`, and is online at `https://zeroalpha.web.app/bokbok/privacy`.
5. **Build** with `./gradlew :app:bundleRelease`. The file is `app/build/outputs/bundle/release/app-release.aab`.

## In Play Console, the first time

**Create app.** Name `Bokbok: Text to Speech`, English (United States), App, Free.

**Testing > Internal testing > Create new release.** Accept Google's app signing, upload the bundle, take the notes from
`release-notes/en-US.txt`, add yourself as a tester, and roll out. Later ones go through `playpub upload --track internal`.

**App content**

| Question | Answer |
|---|---|
| Privacy policy | `https://zeroalpha.web.app/bokbok/privacy` |
| App access | All functionality is available without special access |
| Ads | No |
| Content rating | All other app types. The person's own text is spoken; nothing is shared between users |
| Target audience | 13 and over |
| Advertising ID | No |
| Government, financial, health, news | No |
| Data safety: collects data? | Yes, only by a report that the person sends |
| Data safety: type | App activity > Other user-generated content. Collected, not shared, optional, for app functionality |
| Data safety: encrypted in transit | Yes |
| Data safety: deletion on request | Yes, by email |

Check the data safety answers against Google's definitions when you fill them in.

**Foreground services.** Play asks why, and for a short video of each:

- *Media playback:* reads a text or book aloud while the screen is off. Show: press Play, lock the phone, it goes on.
- *Data sync:* downloads a voice, or saves a long text as audio, after the person leaves the app. Show: start a download,
  leave the app, come back.

**Store settings.** Category Productivity, the email of the developer account, website `https://zeroalpha.web.app`.

**Store listing.** After the first upload by hand: `playpub listings push --images --dry-run`, then without `--dry-run`.

## Before production

Look at the pre-launch report. Try on a real phone: headphones pulled out, a call, and sharing from another app.
