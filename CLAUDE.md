# Working on Bokbok

## Tests

- For each change, run only the tests it affects, plus `cargo fmt --check` and clippy for the features that changed.
- Run the full test sets once per release, through `scripts/release.sh`.
- Use phones and emulators only for changes that concern them, and run only the affected tests there.
- Add a test only for a fault that a user would notice.
- Keep the existing tests.

## Reviews

- Review each change once. Do not review the fixes again.
- Fix what a user would notice, and anything that harms the sound.
- List rare cases in the hand-over instead of building or testing them.

## Handing over

- Commit finished work straight to `main`, without a pull request.
- Hand over without waiting for tests that the release runs.
- Say what ran and what did not.
