import unicodedata

from vieasr_kd.data.text import normalize_text, oov_chars


def test_nfc_and_nfd_normalise_identically():
    s = "Người Việt Nam"
    assert normalize_text(unicodedata.normalize("NFD", s)) == normalize_text(s) == "người việt nam"


def test_punctuation_and_spaces_removed():
    assert normalize_text("  Hồi đó,  mà nói... Chứ không?  ") == "hồi đó mà nói chứ không"


def test_oov_chars_ignores_spaces():
    assert oov_chars(["ab c", "aé"], vocab="abc") == {"é": 1}
