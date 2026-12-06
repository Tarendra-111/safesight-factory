import io
import re

from PIL import Image

from conftest import make_scene, obj, room
from safesight import renderer
from safesight.scene_factory import generate_scene


def test_svg_and_png_are_written_with_hashes(tmp_path):
    s = generate_scene(7, 2)
    art = renderer.render_scene(s, tmp_path / "scene.svg")
    assert art.path.exists() and art.png_path.exists() and art.svg_path.exists()
    svg = art.svg_path.read_text()
    assert 'width="960"' in svg and 'height="640"' in svg
    assert re.fullmatch(r"[0-9a-f]{64}", art.sha256) and re.fullmatch(r"[0-9a-f]{64}", art.png_sha256)
    assert art.renderer_version.startswith("svgpil-")


def test_rendering_is_deterministic_and_content_sensitive(tmp_path):
    s = generate_scene(7, 2)
    a = renderer.render_scene(s, tmp_path / "a.svg")
    b = renderer.render_scene(s, tmp_path / "b.svg")
    assert a.sha256 == b.sha256 and a.png_sha256 == b.png_sha256
    other = renderer.render_scene(generate_scene(8, 2), tmp_path / "c.svg")
    assert other.png_sha256 != a.png_sha256


def test_images_never_contain_ids_coordinates_or_metadata(tmp_path):
    s = generate_scene(3, 3)
    art = renderer.render_scene(s, tmp_path / "s.svg")
    svg = art.svg_path.read_text()
    for o in s.objects:
        assert o.object_id not in svg
    assert "bbox" not in svg and "reference" not in svg.lower()
    with Image.open(art.png_path) as im:
        assert im.size == (960, 640) and set(im.info) <= {"dpi"}              # no text chunks


def test_visibility_is_pixel_exact_for_occlusion():
    clear = room()
    v = renderer.visibility(clear)
    assert v["worker_1"]["__all__"] == 1.0 and v["worker_1"]["label"] == 1.0
    # a pallet in front of the legs hides part of the worker but not the head or torso
    occ = room([obj("pallet_9", "pallet", 280, 346, 64, 44, label="P9")])
    vo = renderer.visibility(occ)["worker_1"]
    assert vo["head"] == 1.0 and vo["torso"] == 1.0 and 0.0 < vo["legs"] < 1.0
    # a pallet over the torso hides evidence needed for attribute questions
    cover = room([obj("pallet_9", "pallet", 280, 330, 64, 44, label="P9")])
    assert renderer.visibility(cover)["worker_1"]["torso"] < 0.95


def test_label_occlusion_is_detected():
    s = room([obj("pallet_9", "pallet", 270, 280, 80, 90, label="P9")])           # in front of W1, covering its label tag
    assert renderer.visibility(s)["worker_1"]["label"] < 0.9


def test_overlay_does_not_mutate_the_source_image():
    s = room()
    img = renderer.render_image(s)
    before = img.tobytes()
    out = renderer.overlay_evidence(img, s, ["worker_1", "missing_id"])
    assert img.tobytes() == before and out.tobytes() != before
    buf = io.BytesIO()
    out.save(buf, format="PNG")
    assert buf.tell() > 1000


def test_every_object_kind_renders_without_error():
    s = generate_scene(19, 4)
    kinds = {o.kind for o in s.objects}
    assert {"worker", "forklift", "pallet", "exit", "zone"} <= kinds
    assert len(renderer.build_prims(s)) > 100
