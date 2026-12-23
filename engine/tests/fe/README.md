# Texts for testing the front end

`corpus.jsonl` was made by [`make_fe_corpus.py`](../../tools/make_fe_corpus.py). Part of its texts are sentences from the
documentation of Python (the module `pydoc_data.topics`), unchanged, alone and joined into longer texts. They are
© 2001-2026 Python Software Foundation, under the [PSF License](../../licenses/PSF-Python-3.11.txt).
[`rust/tests/data/frontend.txt`](../../../rust/tests/data/frontend.txt) has a selection of the corpus, including some of
these sentences, with their phonemes.

The words, names and phrases are from the lists in `/usr/share/dict` on macOS. All other texts were written or generated
for this project.

These texts are for tests only. No library or package contains them.
