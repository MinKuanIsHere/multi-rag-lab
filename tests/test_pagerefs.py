from rag_api.pagerefs import page_refs, printed_labels, referenced_pages

SPREAD = ("Research Excellence\nsome body text here\n\n"
          "4 Graduate Studies & Professional Learning      Graduate Studies & Professional Learning 5\n")


def test_english_refs():
    assert page_refs("How many people with scarf are there in  Page 5?") == [5]
    assert page_refs("see p. 3 and slide 12, then page 3 again") == [3, 12]
    assert page_refs("pages are good") == []
    assert page_refs(None) == []


def test_chinese_refs():
    assert page_refs("解析第一頁") == [1]
    assert page_refs("第 12 頁和第二十一頁") == [12, 21]
    assert page_refs("第十页") == [10]


def test_printed_labels_spread():
    assert printed_labels(SPREAD) == [4, 5]
    assert printed_labels("no numbers at all\njust words") == []


def test_section_heading_is_not_a_label():
    assert printed_labels("1 Introduction\nbody text\nmore body\nand more\nfinal words\nlast line") == []
    assert printed_labels("12\nbody text\nmore\nmore\nmore\nend") == [12]  # a header line that is only a number


def _page(pid, file_id, no, text=""):
    return {"id": pid, "file_id": file_id, "page_no": no, "text": text}


def test_referenced_pages_two_files():
    pages = [_page(1, 1, 1), _page(2, 1, 2), _page(3, 1, 3), _page(4, 2, 1), _page(5, 2, 2), _page(6, 3, 1)]
    files = {1: "pdf", 2: "pdf", 3: "html"}
    assert referenced_pages(pages, files, [1, 99]) == [1, 4]


def test_referenced_pages_by_label():
    pages = [_page(10, 1, 3), _page(11, 1, 4, SPREAD)]
    assert referenced_pages(pages, {1: "pdf"}, [5]) == [11]
