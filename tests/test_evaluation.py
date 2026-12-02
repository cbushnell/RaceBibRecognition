from PIL import Image

from bib_recognition import evaluation as ev
from bib_recognition.results import final_bibs


def write(path, text):
    path.write_text(text, encoding="utf-8")
    return path


def test_load_labels_formats(tmp_path):
    p = write(tmp_path / "labels.csv",
              "filename,bibs\n# comment\na.jpg,1234 5678\nb.jpg,\nc.jpg,\"11;22|33\"\n")
    assert ev.load_labels(p) == {"a.jpg": {"1234", "5678"}, "b.jpg": set(), "c.jpg": {"11", "22", "33"}}
    assert ev.load_labels(tmp_path / "missing.csv") == {}


def test_score_and_aggregate():
    images = [
        {"predicted": {"1": "associated", "2": "body"}, "expected": ["1", "3"],
         "score": ev.score_image({"1": "associated", "2": "body"}, {"1", "3"})},
        {"predicted": {"5": "face"}, "expected": ["5"], "score": ev.score_image({"5": "face"}, {"5"})},
        {"predicted": {"9": "ocr"}, "expected": None, "score": ev.score_image({"9": "ocr"}, None)},
    ]
    assert images[0]["score"] == {"labelled": True, "tp": ["1"], "fp": ["2"], "fn": ["3"], "pass": False}
    m = ev.aggregate(images)
    assert (m["labelled_images"], m["passed_images"]) == (2, 1)
    assert m["overall"]["tp"] == 2 and m["overall"]["fp"] == 1 and m["overall"]["fn"] == 1
    assert m["by_source"]["body"] == {"total": 1, "correct": 0, "wrong": 1, "precision": 0.0}
    assert m["by_source"]["ocr"]["precision"] is None  # only on unlabelled images


def test_compare_baseline():
    images = [{"predicted": {"1": "associated", "2": "body"}, "baseline_predicted": {"1": "associated", "7": "face"},
               "expected": ["1", "2"], "score": {"labelled": True}}]
    totals = ev.compare_baseline(images)
    assert images[0]["baseline_diff"] == {"gained": ["2"], "lost": ["7"]}
    assert totals["gained_correct"] == 1 and totals["lost_correct"] == 0 and totals["changed_images"] == 1


def fake_result(path):
    bib = {"number": "1234", "original_number": "1284", "bbox": [150, 330, 140, 70], "size": 140, "confidence": 0.81}
    import numpy as np
    person = {"bbox": [np.int64(20), 20, 340, 480], "confidence": np.float32(0.99)}  # numpy like the detectors
    return {
        "image": Image.new("RGB", (512, 512), "white"),
        "image_path": str(path),
        "width": 512, "height": 512,
        "ocr_result": {"<OCR_WITH_REGION>": {"labels": ["1284", "x9"]}},
        "faces": [], "people": [person], "bib_boxes": [bib],
        "associations": [
            {"face": None, "person": person, "bib_number": "1234", "bib_bbox": bib["bbox"], "match_distance": 0.1,
             "confidence": {"person": 0.99, "bib_ocr": 0.81, "is_confident": True, "association_source": "torso"}},
            {"face": {"bbox": [400, 40, 50, 50], "confidence": 0.9}, "person": None, "bib_number": "77",
             "bib_bbox": None, "retroactive_match": True, "match_source": "body", "match_distance": 0.5,
             "confidence": {"face": 0.9}},
        ],
    }


def test_final_bibs_provenance():
    assert final_bibs(fake_result("a.jpg")) == {"1284": "ocr", "1234": "associated", "77": "body"}
    assert final_bibs(fake_result("a.jpg"), include_all_detected_bibs=False) == {"1234": "associated", "77": "body"}


def test_report_end_to_end(tmp_path):
    result = fake_result(tmp_path / "<b>a.jpg")
    predicted = final_bibs(result)
    summary = ev.summarize_result(result, predicted, {"1234", "4321"})
    img = ev.annotate(result["image"], summary)
    assert img.size == (512, 512) and img.getpixel((20, 20)) != (255, 255, 255)  # person box drawn

    summary["annotated"] = "0000_a.jpg"
    summary["baseline_predicted"] = {"1234": "associated"}
    images = [summary]
    baseline = ev.compare_baseline(images)
    run = {"id": "r1", "started": "now", "image_dir": str(tmp_path), "labels": "labels.csv", "config": {"x": 1}}
    report = ev.write_outputs(tmp_path / "out", run, images, ev.aggregate(images), baseline)

    page = report.read_text()
    assert "&lt;b&gt;a.jpg" in page and "<b>a.jpg" not in page  # filenames escaped
    assert "Download labels.csv" in page and "4321" in page   # missed bib shown
    assert (tmp_path / "out" / "results.json").is_file()


def test_without_bibs_drops_excluded_numbers_only():
    from bib_recognition.results import parse_bib_list, without_bibs
    rec = {'bib_boxes': [{'number': '2026'}, {'number': '3437'}], 'ocr_labels': ['2026', '3437', '2026']}
    out = without_bibs(rec, parse_bib_list(' 2025, 2026 ,'))
    assert [b['number'] for b in out['bib_boxes']] == ['3437'] and out['ocr_labels'] == ['3437']
    assert len(rec['bib_boxes']) == 2  # input record untouched
    assert without_bibs(rec, set()) is rec
