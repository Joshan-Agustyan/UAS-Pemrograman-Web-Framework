import numpy as np
import pandas as pd

from app.ml.preprocessing import (author_tokens, build_book_tags, build_book_text,
                                  build_index_mappings, build_interaction_matrix, clean_books,
                                  clean_ratings, is_generic_tag, normalize_text, split_tags)


def test_clean_ratings_removes_invalid_duplicate_and_unknown_rows():
    raw = pd.DataFrame({
        "user_id": [1, 1, 1, 2, 2, 3, 0],
        "book_id": [10, 10, 11, 10, 99, 11, 10],
        "rating": [3, 5, 4, 7, 4, np.nan, 4],
    })
    report = {}
    out = clean_ratings(raw, [10, 11], report)
    # (1,10) duplikat -> hanya yang terakhir (5); rating 7 invalid; book 99 tak dikenal;
    # rating NaN dan user_id 0 dibuang
    assert sorted(zip(out.user_id, out.book_id, out.rating)) == [(1, 10, 5), (1, 11, 4)]
    assert report["ratings_duplicates_removed"] == 1
    assert report["ratings_invalid_value_removed"] == 1
    assert report["ratings_unknown_book_removed"] == 1


def test_clean_books_fallback_title_year_and_duplicates():
    raw = pd.DataFrame({
        "book_id": [1, 1, 2, 3], "goodreads_book_id": [11, 11, 12, 13],
        "authors": ["A", "A", None, "C"], "original_publication_year": [1999.0, 1999.0, np.nan, 99999.0],
        "original_title": ["Orig One", "Orig One", "Orig Two", ""],
        "title": ["", "", "Title Two", ""], "average_rating": [4.0, 4.0, 9.0, 3.0],
        "ratings_count": [10, 10, None, 5], "image_url": ["u", "u", None, "x"],
    })
    out = clean_books(raw)
    assert list(out["book_id"]) == [1, 2]                  # id 3 tanpa judul dibuang, duplikat dibuang
    assert out.loc[0, "title"] == "Orig One"               # fallback ke original_title
    assert out.loc[1, "authors"] == "Unknown"
    assert pd.isna(out.loc[1, "publication_year"]) and out.loc[0, "publication_year"] == 1999
    assert pd.isna(out.loc[1, "average_rating"])           # 9.0 tidak valid
    assert out.loc[1, "ratings_count"] == 0 and out.loc[1, "image_url"] == ""


def test_generic_tag_detection():
    for name in ["to-read", "favorites", "currently-reading", "2014-reads", "owned", "read-in-2013"]:
        assert is_generic_tag(name), name
    for name in ["fantasy", "young-adult", "science-fiction", "historical-fiction", "20th-century"]:
        assert not is_generic_tag(name), name


def test_build_book_tags_uses_goodreads_id_and_filters_generic():
    books = pd.DataFrame({"book_id": [1, 2], "goodreads_book_id": [500, 600]})
    tags = pd.DataFrame({"tag_id": [1, 2, 3], "tag_name": ["fantasy", "to-read", "magic"]})
    bt = pd.DataFrame({"goodreads_book_id": [500, 500, 500, 500, 600, 999],
                       "tag_id": [1, 2, 3, 1, 2, 1], "count": [10, 999, 5, 10, 50, 7]})
    report = {}
    result = build_book_tags(bt, tags, books, top_n=5, report=report)
    assert result == {1: ["fantasy", "magic"]}              # duplikat digabung, generik dibuang
    assert report["books_without_tags"] == 1                # buku 2 hanya punya tag generik
    assert "to-read" in report["generic_tags_top_removed"]


def test_text_features():
    assert normalize_text("The Hunger Games (#1)!") == "the hunger games 1"
    assert author_tokens("J.K. Rowling, Mary GrandPré") == ["author_j_k_rowling", "author_mary_grandpré"]
    assert author_tokens("Unknown") == []
    text = build_book_text("Dune", "Frank Herbert", ["science-fiction", "classics"], author_weight=2)
    assert text.count("author_frank_herbert") == 2
    assert "science_fiction" in text and "classics" in text
    assert split_tags("fantasy, young-adult") == ["fantasy", "young-adult"] and split_tags(None) == []


def test_mappings_and_interaction_matrix():
    books = pd.DataFrame({"book_id": [30, 10, 20], "title": ["c", "a", "b"]})
    ratings = pd.DataFrame({"user_id": [7, 7, 9], "book_id": [10, 30, 20], "rating": [5, 3, 4]})
    data = build_index_mappings(books, ratings)
    assert list(data.book_ids) == [10, 20, 30] and list(data.user_ids) == [7, 9]
    m = build_interaction_matrix(data.user_idx, data.item_idx, data.ratings, data.n_users, data.n_items)
    assert m.shape == (2, 3) and m[0, 0] == 5 and m[0, 2] == 3 and m[1, 1] == 4 and m.nnz == 3
