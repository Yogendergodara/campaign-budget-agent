import json

from agent import config, media
from agent.media import describe, extract_frames, frame_times
from conftest import make_llm
from fakes import FakeClient, schema_name, scripted_handler


def calls_of(client):
    return [schema_name(c) for c in client.calls]


def test_video_frames_come_from_segment_starts_resized_and_capped(store):
    ad = store.ad["ad_198"]  # 15 s video whose deliveries played windows starting at 0, 1.0, 1.66, 3.69, 6.3 ...
    path = config.DATASET_DIR / ad.media_path
    times = frame_times(store, ad.media_path, media._duration_ms(path))
    assert times == sorted(times) and len(times) == media.MAX_FRAMES
    assert {6300, 3691, 1663} <= set(times)
    frames = extract_frames(path, times)
    assert len(frames) == 8 and all(f.startswith(b"\xff\xd8") for f in frames)
    import cv2
    import numpy as np
    shape = cv2.imdecode(np.frombuffer(frames[0], np.uint8), cv2.IMREAD_COLOR).shape
    assert max(shape[:2]) <= media.FRAME_SIDE


def test_an_image_is_sent_directly_and_described_once(store, llm_env):
    client = FakeClient(scripted_handler())
    llm = make_llm(llm_env, mistral=client)
    ad = store.ad["ad_64"]  # a jpg
    first, second = describe(llm, store, ad), describe(llm, store, ad)
    assert first == second and first.on_screen_text == ["Order ahead"]
    assert len(client.calls) == 1 and len(client.calls[0]["messages"][1]["content"]) == 2  # text + one image
    (cached,) = (config.CACHE_DIR / "media").glob("*.json")
    assert json.loads(cached.read_text(encoding="utf-8"))["media_path"] == ad.media_path


def test_a_video_is_sent_as_at_most_eight_frames_in_one_call(store, llm_env):
    client = FakeClient(scripted_handler())
    describe(make_llm(llm_env, mistral=client), store, store.ad["ad_198"])
    parts = client.calls[0]["messages"][1]["content"]
    assert len(parts) == 1 + 8 and "frame 1 = 00:00" in parts[0]["text"]


def test_two_ads_sharing_a_file_share_one_description(store, llm_env):
    client = FakeClient(scripted_handler())
    llm = make_llm(llm_env, mistral=client)
    describe(llm, store, store.ad["ad_198"])
    describe(llm, store, store.ad["ad_199"])  # same master file
    assert len(client.calls) == 1


def test_the_vision_call_cap_is_hard(store, llm_env, monkeypatch):
    monkeypatch.setattr(media, "MAX_VISION_CALLS", 1)
    client = FakeClient(scripted_handler())
    llm = make_llm(llm_env, mistral=client)
    assert describe(llm, store, store.ad["ad_64"]) is not None
    assert describe(llm, store, store.ad["ad_198"]) is None  # cap reached
    assert media.vision_calls_used() == 1 and len(client.calls) == 1


def test_missing_media_and_failed_calls_give_none_and_are_not_counted(store, llm_env):
    from agent.models import Ad
    llm = make_llm(llm_env, mistral=FakeClient(lambda kw: "not json"))
    assert describe(llm, store, Ad("x", "c", "copy", None, "", "campaign", "b")) is None
    assert describe(llm, store, store.ad["ad_64"]) is None
    assert media.vision_calls_used() == 0
