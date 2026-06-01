# -*- coding: utf-8 -*-
"""feedback_engine.py unit 테스트 — docs/2-3-6 (Phase 8-G).

Phase 8-A~8-F (quality_gate) 패턴 일관 — 신규 모듈 = 신규 test 파일.

⚠️ docs §4 16 룰 매트릭스 + §3-4 status 분기 + §3-5 출력 한도 정합 검증.

12 case (sanity 16 case 중 핵심 이식):
- A. status 분기 (3): success+typical / low_conf+primary / failed+primary
- B. 룰 매트릭스 (5): foot RFS+MFS+FFS / Uncertain / knee Below + Above / trunk Above
- C. 분산 + 출력 한도 (2): foot IQR 위반 / 화면 한도 3 + TTS 1
- D. edge (2): knee/trunk None skip / 모두 None success → []
"""
from __future__ import annotations

import pytest

from choborunner_ai.feedback_engine import (
    FeedbackContext,
    _assign_tts_slot,
    compute_feedback_messages,
)


def _ctx_default(**overrides) -> FeedbackContext:
    """기본 ctx 빌더 — 모두 None/typical default."""
    defaults = dict(
        status="success",
        primary_reason_code=None,
        trunk_classification=None,
        knee_classification=None,
        foot_dominant=None,
        foot_iqr=None,
        knee_iqr=None,
        trunk_iqr=None,
        uncertain_stride_count=0,
    )
    defaults.update(overrides)
    return FeedbackContext(**defaults)


# ============================================================
# A. status 분기 (docs §3-4)
# ============================================================


def test_feedback_success_all_typical_screen_limit():
    """success + 모두 typical + 분산 작음 → 화면 3 한도 (good_pace 잘림)."""
    ctx = _ctx_default(
        trunk_classification="forward_lean",
        knee_classification="typical",
        foot_dominant="MFS",
        foot_iqr=(1.0, 3.0), knee_iqr=(17.0, 19.0), trunk_iqr=(6.0, 8.0),
    )
    out = compute_feedback_messages(ctx)
    assert len(out) == 3
    assert all(m.category == "posture_info" for m in out)


def test_feedback_low_confidence_with_primary():
    """low_confidence + primary + 자세 → system_info(primary) + 자세 confidence_prefix=True.

    TTS 1개 한도는 compute_feedback_messages 단독이 아니라 _assign_tts_slot 헬퍼가
    적용한다 (5/27 정독 fix: 슬롯 부여는 dedup 후 실제 송신 집합에 대해서만).
    본 테스트는 compute → 슬롯 부여 파이프라인 end-to-end 불변을 검증한다.
    """
    ctx = _ctx_default(
        status="low_confidence", primary_reason_code="low_ic_confidence",
        trunk_classification="above_typical", knee_classification="below_typical",
        foot_dominant="RFS",
    )
    out = _assign_tts_slot(compute_feedback_messages(ctx))
    sys_msgs = [m for m in out if m.category == "system_info"]
    assert len(sys_msgs) == 1
    assert sys_msgs[0].confidence_prefix is False  # system_info prefix X

    posture_msgs = [m for m in out if m.category != "system_info"]
    assert all(m.confidence_prefix for m in posture_msgs)  # 자세 prefix=True

    tts_count = sum(1 for m in out if m.tts_enabled)
    assert tts_count == 1  # TTS 1개 한도 (슬롯 부여 후 검증)


def test_feedback_failed_only_system_info():
    """failed + primary → system_info(primary) 1개만, 자세 룰 skip."""
    ctx = _ctx_default(
        status="failed", primary_reason_code="foot_out_of_frame",
        trunk_classification="above_typical", knee_classification="below_typical",
        foot_dominant="RFS",
    )
    out = compute_feedback_messages(ctx)
    assert len(out) == 1
    assert out[0].category == "system_info"
    assert "발이 화면 아래" in out[0].display_text


# ============================================================
# B. 룰 매트릭스 (docs §4-1/§4-2/§4-3)
# ============================================================


@pytest.mark.parametrize(
    "foot_dominant,expected_substr",
    [("RFS", "뒤꿈치 중심"), ("MFS", "발 중간 부위"), ("FFS", "앞발 중심")],
)
def test_feedback_foot_strike_patterns(foot_dominant, expected_substr):
    """§4-1 foot strike 3 패턴 모두 posture_info + TTS False."""
    ctx = _ctx_default(foot_dominant=foot_dominant)
    out = compute_feedback_messages(ctx)
    assert len(out) == 1
    assert out[0].category == "posture_info"
    assert out[0].tts_enabled is False
    assert expected_substr in out[0].display_text


def test_feedback_foot_uncertain_5_strides():
    """§4-1 Uncertain 5 stride 이상 지속 → system_info + TTS True."""
    ctx = _ctx_default(foot_dominant=None, uncertain_stride_count=5)
    out = compute_feedback_messages(ctx)
    assert len(out) == 1
    assert out[0].category == "system_info"
    assert out[0].tts_enabled is True
    assert "착지 패턴이 안정적이지 않" in out[0].tts_text


def test_feedback_knee_below_typical_warning():
    """§4-2 knee Below Typical → posture_warning + TTS True."""
    ctx = _ctx_default(knee_classification="below_typical")
    out = compute_feedback_messages(ctx)
    assert out[0].category == "posture_warning"
    assert out[0].tts_enabled is True
    assert "무릎 굴곡이 작은" in out[0].tts_text


def test_feedback_knee_above_typical_warning():
    """§4-2 knee Above Typical → posture_warning + TTS True."""
    ctx = _ctx_default(knee_classification="above_typical")
    out = compute_feedback_messages(ctx)
    assert out[0].category == "posture_warning"
    assert "많이 굽혀지고" in out[0].tts_text


def test_feedback_trunk_above_typical_warning():
    """§4-3 trunk Above Typical → posture_warning + TTS True."""
    ctx = _ctx_default(trunk_classification="above_typical")
    out = compute_feedback_messages(ctx)
    assert out[0].category == "posture_warning"
    assert "많이 기울어져" in out[0].tts_text


# ============================================================
# C. 분산 + 출력 한도 (docs §4-4 + §3-5)
# ============================================================


def test_feedback_variance_foot_iqr_violation():
    """§4-4 foot IQR 위반 → VARIANCE_MESSAGE 1개 (system_info + TTS True)."""
    ctx = _ctx_default(
        foot_iqr=(0.0, 10.0),  # 폭 10 > 5 위반
        knee_iqr=(17.0, 19.0), trunk_iqr=(6.0, 8.0),
    )
    out = compute_feedback_messages(ctx)
    assert len(out) == 1
    assert out[0].category == "system_info"
    assert "측정 분산" in out[0].display_text


def test_feedback_screen_limit_3_tts_limit_1():
    """§3-5 출력 한도 — 화면 3개 (compute_feedback_messages) + TTS 1개 (_assign_tts_slot).

    warning 2 + variance 1 + posture_info 1 → priority 정렬 후 3개 한도.
    TTS 슬롯은 별도 헬퍼가 dedup 후 적용 (5/27 정독 fix). 본 테스트는 두 단계 end-to-end.
    """
    ctx = _ctx_default(
        trunk_classification="above_typical",  # warning
        knee_classification="below_typical",  # warning
        foot_dominant="MFS",  # info
        foot_iqr=(0.0, 10.0),  # variance system_info
        knee_iqr=(17.0, 19.0), trunk_iqr=(6.0, 8.0),
    )
    out = _assign_tts_slot(compute_feedback_messages(ctx))
    assert len(out) == 3
    # priority 정렬: system_info(1) > warning(2) > warning(2)
    assert out[0].category == "system_info"
    assert out[1].category == "posture_warning"
    assert out[2].category == "posture_warning"
    tts_count = sum(1 for m in out if m.tts_enabled)
    assert tts_count == 1


# ============================================================
# D. edge case
# ============================================================


def test_feedback_classification_none_skip():
    """lock 8-G-13 — knee/trunk None → 해당 지표 skip, foot만 평가."""
    ctx = _ctx_default(
        foot_dominant="RFS",
        # knee_classification=None, trunk_classification=None (default)
    )
    out = compute_feedback_messages(ctx)
    assert len(out) == 1
    assert out[0].metric == "foot_strike"


def test_feedback_all_none_success_empty():
    """모두 None + status='success' → 빈 list."""
    ctx = _ctx_default()
    out = compute_feedback_messages(ctx)
    assert out == []


# ============================================================
# E. TTS 슬롯 부여 (_assign_tts_slot) — 5/27 정독 fix 회귀 테스트
# ============================================================
#
# 5/27 정독 root cause: 슬롯 부여가 빈도 dedup 이전에 일어나면 priority 1 메시지가
# cooldown으로 drop된 cycle에서 priority 2 메시지가 이미 tts_enabled=False로
# override된 채 송신됨. 본 fix는 슬롯 부여를 dedup 이후로 이전한 헬퍼
# `_assign_tts_slot`으로 분리. 본 카테고리는 헬퍼 단독 동작 + dedup 후 호출 패턴을
# 검증한다.


def test_assign_tts_slot_priority1_dropped_then_priority2_keeps_tts():
    """★ 본 버그 직격 — priority 1이 dedup으로 drop된 cycle에서 priority 2가 tts=True 유지.

    시나리오: compute_feedback_messages 결과(p1 VARIANCE + p2 KNEE warning)에서
    빈도 dedup이 p1을 drop했다고 시뮬레이션 → 남은 [p2 KNEE]에 _assign_tts_slot
    적용. 슬롯 부여 후 p2가 tts_enabled=True여야 한다 (정정 전: p1이 슬롯 차지 →
    p2 override → dedup이 p1 drop → p2 False 잔존 버그).
    """
    ctx = _ctx_default(
        knee_classification="above_typical",  # p2 warning, tts=True
        foot_iqr=(0.0, 10.0),  # p1 VARIANCE, tts=True
        knee_iqr=(17.0, 19.0), trunk_iqr=(6.0, 8.0),
    )
    raw = compute_feedback_messages(ctx)
    # 검증 전제 — compute 출력에 p1 VARIANCE + p2 KNEE 두 메시지 모두 tts_enabled=True
    p1_msgs = [m for m in raw if m.priority == 1]
    p2_msgs = [m for m in raw if m.priority == 2]
    assert len(p1_msgs) == 1 and p1_msgs[0].tts_enabled is True
    assert len(p2_msgs) == 1 and p2_msgs[0].tts_enabled is True

    # 빈도 dedup이 p1을 drop했다고 시뮬레이션 — 남은 list에 슬롯 부여
    after_dedup = [m for m in raw if m.priority != 1]
    out = _assign_tts_slot(after_dedup)
    assert len(out) == 1
    assert out[0].priority == 2
    assert out[0].tts_enabled is True  # ★ 본 fix 핵심


def test_assign_tts_slot_two_priority2_first_wins():
    """priority 2 두 개 동시 → 첫 메시지 tts=True, 두 번째 tts=False."""
    ctx = _ctx_default(
        knee_classification="below_typical",  # p2 warning
        trunk_classification="above_typical",  # p2 warning
    )
    raw = compute_feedback_messages(ctx)
    out = _assign_tts_slot(raw)
    # 두 p2 메시지가 priority 2 동일 — sort stable이므로 compute 추가 순서 유지
    assert len(out) == 2
    assert all(m.priority == 2 for m in out)
    assert out[0].tts_enabled is True
    assert out[1].tts_enabled is False


def test_assign_tts_slot_invariant_at_most_one_tts():
    """불변: _assign_tts_slot 결과에는 tts_enabled=True 메시지가 최대 1개 (항상)."""
    # 여러 시나리오에서 불변 검증
    scenarios = [
        # (description, ctx kwargs)
        ("p1 + p2 + p2", dict(
            knee_classification="above_typical",
            trunk_classification="above_typical",
            foot_iqr=(0.0, 10.0), knee_iqr=(17.0, 19.0), trunk_iqr=(6.0, 8.0),
        )),
        ("p1 single", dict(foot_iqr=(0.0, 10.0), knee_iqr=(17.0, 19.0), trunk_iqr=(6.0, 8.0))),
        ("p2 single", dict(knee_classification="above_typical")),
        ("p3 single (RFS info)", dict(foot_dominant="RFS")),
        ("empty (모두 None)", dict()),
        ("uncertain p1", dict(foot_dominant=None, uncertain_stride_count=5)),
    ]
    for desc, kw in scenarios:
        ctx = _ctx_default(**kw)
        raw = compute_feedback_messages(ctx)
        out = _assign_tts_slot(raw)
        tts_count = sum(1 for m in out if m.tts_enabled)
        assert tts_count <= 1, f"불변 위반 [{desc}]: tts_count={tts_count} > 1"


def test_assign_tts_slot_priority1_kept_priority2_overridden():
    """회귀: priority 1이 살아남는 정상 케이스 → p1만 tts=True, p2 tts=False (기존 동작 보존).

    5/27 fix 이전 동작과 동등 — 정상 cycle(p1 살아 있음)에서 슬롯이 p1에 할당,
    p2가 override되는 패턴은 변하지 않는다.
    """
    ctx = _ctx_default(
        status="low_confidence", primary_reason_code="low_ic_confidence",
        knee_classification="above_typical",  # p2 warning
    )
    raw = compute_feedback_messages(ctx)
    out = _assign_tts_slot(raw)
    p1_msgs = [m for m in out if m.priority == 1]
    p2_msgs = [m for m in out if m.priority == 2]
    assert len(p1_msgs) == 1
    assert p1_msgs[0].tts_enabled is True
    assert len(p2_msgs) == 1
    assert p2_msgs[0].tts_enabled is False  # 슬롯 p1 차지 → p2 override


def test_assign_tts_slot_warning_p2_beats_posture_info_p3():
    """case A 안전성: 가상 입력 [p2 warning tts=True + p3 posture_info tts=True]
    → 슬롯이 priority 순으로 p2에 부여, p3 override (5/31 증상 정합).

    현재 compute_feedback_messages는 p2 warning과 GOOD_PACE(p3 tts=True)를 동일
    ctx에서 동시 생성하지 않는다(case B — 본 파일 test_no_p2_warning_and_good_pace_*).
    그러나 헬퍼 자체는 미래 정책 변경(GOOD_PACE dead code 해소 등)에서 p2+p3
    공존이 발생할 가능성에 대비, priority 순 슬롯 부여 동작을 단독 검증한다.

    raw [p2 warn tts=True, p3 GOOD_PACE-like tts=True] → 슬롯이 p2 받음 →
    p3가 override False. 5/31 증상("화면 경고 / 음성 GOOD_PACE 정합 안 됨")이
    혹시 case A로 발생한다면 본 fix로 해소됨을 보장.
    """
    from choborunner_ai.result_serializer import FeedbackMessage

    # priority 정렬된 입력 직접 구성 (compute 거치지 않음 — 헬퍼 단독 검증)
    p2_warn = FeedbackMessage(
        category="posture_warning",
        metric="knee_flexion",
        tts_text="무릎이 많이 굽혀지고 있어요.",
        display_text="(경고 display)",
        priority=2,
        tts_enabled=True,
        confidence_prefix=False,
    )
    p3_good_pace_like = FeedbackMessage(
        category="posture_info",
        metric=None,
        tts_text="좋은 페이스 유지해주세요.",
        display_text="(GOOD_PACE display)",
        priority=3,
        tts_enabled=True,
        confidence_prefix=False,
    )
    out = _assign_tts_slot([p2_warn, p3_good_pace_like])
    assert len(out) == 2
    assert out[0].priority == 2
    assert out[0].tts_enabled is True  # ★ p2 슬롯 차지
    assert out[1].priority == 3
    assert out[1].tts_enabled is False  # ★ p3 override (5/31 증상 정합 가드)


@pytest.mark.parametrize(
    "knee_cls,trunk_cls,foot_dom,iqrs",
    [
        # 경고가 트리거되는 다양한 입력 조합 — 모두 GOOD_PACE 동시 생성 X 검증
        ("below_typical", "forward_lean", "MFS",
         {"foot": (1.0, 3.0), "knee": (17.0, 19.0), "trunk": (6.0, 8.0)}),
        ("above_typical", "forward_lean", "RFS",
         {"foot": (1.0, 3.0), "knee": (17.0, 19.0), "trunk": (6.0, 8.0)}),
        ("typical", "above_typical", "MFS",
         {"foot": (1.0, 3.0), "knee": (17.0, 19.0), "trunk": (6.0, 8.0)}),
        ("below_typical", "above_typical", "FFS",
         {"foot": (1.0, 3.0), "knee": (17.0, 19.0), "trunk": (6.0, 8.0)}),
        # IQR 위반 → VARIANCE 동시 + 경고 (지표 자체는 정상이지만 분산 큼)
        ("typical", "forward_lean", "MFS",
         {"foot": (0.0, 10.0), "knee": (17.0, 19.0), "trunk": (6.0, 8.0)}),
    ],
)
def test_no_p2_warning_and_good_pace_in_same_output(
    knee_cls, trunk_cls, foot_dom, iqrs
):
    """case B 불변: 경고(p2 OR p1 VARIANCE)가 트리거되는 입력에서 GOOD_PACE는 생성되지 않는다.

    5/31 증상 분석: GOOD_PACE(p3 tts=True) 트리거 조건과 p2 warning(KNEE/TRUNK
    경계 밖) / p1 VARIANCE(IQR 위반) 조건은 docs/2-3-6 §4-2/§4-3/§4-4/§4-5 정책
    상 mutually exclusive. 본 테스트는 다양한 경계 외 조합에서 GOOD_PACE 메시지가
    절대 raw 출력에 포함되지 않음을 검증한다.

    GOOD_PACE display_text 식별: feedback_engine.GOOD_PACE_MESSAGE[1] 정합.
    """
    from choborunner_ai.feedback_engine import GOOD_PACE_MESSAGE

    ctx = _ctx_default(
        status="success",
        knee_classification=knee_cls,
        trunk_classification=trunk_cls,
        foot_dominant=foot_dom,
        foot_iqr=iqrs["foot"], knee_iqr=iqrs["knee"], trunk_iqr=iqrs["trunk"],
    )
    raw = compute_feedback_messages(ctx)
    good_pace_msgs = [m for m in raw if m.display_text == GOOD_PACE_MESSAGE[1]]
    assert len(good_pace_msgs) == 0, (
        f"GOOD_PACE 생성됨 — case B 불변 위반 "
        f"(knee={knee_cls}, trunk={trunk_cls}, foot={foot_dom}, iqrs={iqrs})"
    )
