"""Simulated Odisha post-cyclone demonstration dataset and idempotent seeder.

IMPORTANT:
All locations, coordinates, media references, damage observations, severity
scores, relief priorities, and human verification records in this module are
ENTIRELY SIMULATED for prototype demonstration and testing. Every record carries
`DataOrigin.SIMULATED` (and coordinates carry `source="simulated_sample"`).
Do NOT treat any entry in this module as real disaster evidence, real GPS
coordinates, or actual drone captures.

Scope: Strictly limited to building damage and road damage (flood and
agricultural damage are excluded).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

from config import AppConfig, ScoringWeightsConfig
from db.database import (
    OverwriteProtectionError,
    get_human_verification,
    get_image_assessment,
    get_location,
    get_media_record,
    init_database,
    save_damage_severity_assessment,
    save_human_verification,
    save_image_assessment,
    save_location,
    save_media_record,
    save_relief_priority_assessment,
)
from schemas import (
    BoundingBoxDetection,
    BuildingDamageObservation,
    DamageDomain,
    DamageSeverityLevel,
    DamageSeverityScore,
    DataOrigin,
    GeoCoordinate,
    HumanVerificationRecord,
    ImageDamageAssessment,
    ImageQualityAssessment,
    LocationRecord,
    MediaRecord,
    QualityIssue,
    QualityStatus,
    ReliefPriorityScore,
    ReliefPriorityTier,
    RoadDamageObservation,
    VerificationStatus,
)

_BASE_TIME = datetime(2026, 11, 15, 6, 0, 0, tzinfo=timezone.utc)


@dataclass(frozen=True)
class SimulatedSeveritySnapshot:
    severity_assessment_id: str
    location_code: str
    score: DamageSeverityScore
    assessed_at: datetime


@dataclass(frozen=True)
class SimulatedPrioritySnapshot:
    priority_assessment_id: str
    location_code: str
    severity_assessment_id: str
    score: ReliefPriorityScore
    assessed_at: datetime


@dataclass(frozen=True)
class SimulatedDataset:
    locations: list[LocationRecord]
    media_records: list[MediaRecord]
    image_assessments: list[ImageDamageAssessment]
    severity_snapshots: list[SimulatedSeveritySnapshot]
    priority_snapshots: list[SimulatedPrioritySnapshot]
    verifications: list[HumanVerificationRecord]


@dataclass
class SeedSummary:
    """Result summary returned by `seed_simulated_sample_data`."""

    db_path: Path
    inserted_locations: int = 0
    skipped_locations: int = 0
    inserted_media: int = 0
    skipped_media: int = 0
    inserted_assessments: int = 0
    skipped_assessments: int = 0
    inserted_severity_snapshots: int = 0
    inserted_priority_snapshots: int = 0
    inserted_verifications: int = 0
    skipped_verifications: int = 0
    protected_uploaded_conflicts: list[str] = field(default_factory=list)


SIMULATED_LOCATIONS: tuple[LocationRecord, ...] = (
    LocationRecord(
        location_code="ODI-SIM-PURI-01",
        area_name="Simulated Coastal Settlement A (Puri)",
        district="Puri",
        coordinates=GeoCoordinate(
            latitude=19.8135,
            longitude=85.8312,
            source="simulated_sample",
        ),
        origin=DataOrigin.SIMULATED,
        created_at=_BASE_TIME,
    ),
    LocationRecord(
        location_code="ODI-SIM-KEND-02",
        area_name="Simulated Block Access Corridor B (Kendrapara)",
        district="Kendrapara",
        coordinates=GeoCoordinate(
            latitude=20.5010,
            longitude=86.4220,
            source="simulated_sample",
        ),
        origin=DataOrigin.SIMULATED,
        created_at=_BASE_TIME + timedelta(minutes=10),
    ),
    LocationRecord(
        location_code="ODI-SIM-BALA-03",
        area_name="Simulated Semi-Urban Cluster C (Balasore)",
        district="Balasore",
        coordinates=GeoCoordinate(
            latitude=21.4934,
            longitude=86.9135,
            source="simulated_sample",
        ),
        origin=DataOrigin.SIMULATED,
        created_at=_BASE_TIME + timedelta(minutes=20),
    ),
    LocationRecord(
        location_code="ODI-SIM-GANJ-04",
        area_name="Simulated Low-Visibility Sector D (Ganjam)",
        district="Ganjam",
        coordinates=None,  # Deliberately omitted to test missing-coordinate handling
        origin=DataOrigin.SIMULATED,
        created_at=_BASE_TIME + timedelta(minutes=30),
    ),
)


def build_simulated_dataset() -> SimulatedDataset:
    """Build the deterministic, clearly labelled simulated Odisha MVP dataset."""
    weights = ScoringWeightsConfig()
    weights_dict = {
        "priority_building_weight": weights.priority_building_weight,
        "priority_road_blockage_weight": weights.priority_road_blockage_weight,
        "priority_uncertainty_review_weight": weights.priority_uncertainty_review_weight,
    }

    media_records = [
        # ODI-SIM-PURI-01: multiple images (before ref + 3 after images covering analysable, uncertain, unusable)
        MediaRecord(
            media_id="sim_media_puri_01_before",
            location_code="ODI-SIM-PURI-01",
            original_filename="sim_puri_01_before_ref.jpg",
            preserved_original_path="data/simulated_samples/sim_puri_01_before_ref.jpg",
            media_type="image",
            capture_phase="before",
            origin=DataOrigin.SIMULATED,
            created_at=_BASE_TIME + timedelta(minutes=1),
        ),
        MediaRecord(
            media_id="sim_media_puri_01_a",
            location_code="ODI-SIM-PURI-01",
            original_filename="sim_puri_01_roofs_road.jpg",
            preserved_original_path="data/simulated_samples/sim_puri_01_roofs_road.jpg",
            media_type="image",
            capture_phase="after",
            origin=DataOrigin.SIMULATED,
            created_at=_BASE_TIME + timedelta(minutes=2),
        ),
        MediaRecord(
            media_id="sim_media_puri_01_b",
            location_code="ODI-SIM-PURI-01",
            original_filename="sim_puri_01_haze_lane.jpg",
            preserved_original_path="data/simulated_samples/sim_puri_01_haze_lane.jpg",
            media_type="image",
            capture_phase="after",
            origin=DataOrigin.SIMULATED,
            created_at=_BASE_TIME + timedelta(minutes=3),
        ),
        MediaRecord(
            media_id="sim_media_puri_01_c",
            location_code="ODI-SIM-PURI-01",
            original_filename="sim_puri_01_blur_dark.jpg",
            preserved_original_path="data/simulated_samples/sim_puri_01_blur_dark.jpg",
            media_type="image",
            capture_phase="after",
            origin=DataOrigin.SIMULATED,
            created_at=_BASE_TIME + timedelta(minutes=4),
        ),
        # ODI-SIM-KEND-02: two images (including video_frame)
        MediaRecord(
            media_id="sim_media_kend_02_a",
            location_code="ODI-SIM-KEND-02",
            original_filename="sim_kend_02_road_cut.jpg",
            preserved_original_path="data/simulated_samples/sim_kend_02_road_cut.jpg",
            media_type="image",
            capture_phase="after",
            origin=DataOrigin.SIMULATED,
            created_at=_BASE_TIME + timedelta(minutes=12),
        ),
        MediaRecord(
            media_id="sim_media_kend_02_b",
            location_code="ODI-SIM-KEND-02",
            original_filename="sim_kend_02_frame_045.jpg",
            preserved_original_path="data/simulated_samples/sim_kend_02_frame_045.jpg",
            media_type="video_frame",
            source_video_path="data/simulated_samples/sim_kend_02_pass.mp4",
            capture_phase="after",
            origin=DataOrigin.SIMULATED,
            created_at=_BASE_TIME + timedelta(minutes=14),
        ),
        # ODI-SIM-BALA-03: clear analysable image showing minor/no structural damage
        MediaRecord(
            media_id="sim_media_bala_03_a",
            location_code="ODI-SIM-BALA-03",
            original_filename="sim_bala_03_intact_cluster.jpg",
            preserved_original_path="data/simulated_samples/sim_bala_03_intact_cluster.jpg",
            media_type="image",
            capture_phase="after",
            origin=DataOrigin.SIMULATED,
            created_at=_BASE_TIME + timedelta(minutes=22),
        ),
        # ODI-SIM-GANJ-04: ONLY unusable imagery (must NOT be scored as zero damage)
        MediaRecord(
            media_id="sim_media_ganj_04_a",
            location_code="ODI-SIM-GANJ-04",
            original_filename="sim_ganj_04_unusable_cloud.jpg",
            preserved_original_path="data/simulated_samples/sim_ganj_04_unusable_cloud.jpg",
            media_type="image",
            capture_phase="after",
            origin=DataOrigin.SIMULATED,
            created_at=_BASE_TIME + timedelta(minutes=32),
        ),
    ]

    image_assessments = [
        # 1. Puri analysable image: major building damage + moderate road damage
        ImageDamageAssessment(
            assessment_id="sim_assess_puri_01_a",
            media_id="sim_media_puri_01_a",
            location_code="ODI-SIM-PURI-01",
            quality=ImageQualityAssessment(
                media_id="sim_media_puri_01_a",
                status=QualityStatus.ANALYSABLE,
                issues=[],
                blur_score=185.0,
                haze_score=0.14,
                width=1920,
                height=1080,
                brightness_score=132.0,
                obstruction_score=0.08,
                requires_human_review=False,
                preserved_original_path="data/simulated_samples/sim_puri_01_roofs_road.jpg",
                notes="Simulated clear aerial view.",
            ),
            building_damage=BuildingDamageObservation(
                observed=True,
                severity=DamageSeverityLevel.MAJOR,
                confidence=0.89,
                affected_count_estimate=7,
                indicators=["detached_roof_sheeting", "partial_masonry_collapse"],
                explanation="Simulated observation: multiple residential roofs stripped and upper wall damage visible.",
            ),
            road_damage=RoadDamageObservation(
                observed=True,
                severity=DamageSeverityLevel.MODERATE,
                confidence=0.82,
                blocked_or_impassable=True,
                indicators=["downed_utility_poles", "fallen_tree_debris"],
                explanation="Simulated observation: primary coastal lane obstructed by debris.",
            ),
            detections=[
                BoundingBoxDetection(
                    detection_id="sim_det_puri_01",
                    domain=DamageDomain.BUILDING,
                    label="damaged_building_roof",
                    confidence=0.88,
                    x_min=140.0,
                    y_min=180.0,
                    x_max=420.0,
                    y_max=390.0,
                    provider="roboflow_simulated",
                ),
                BoundingBoxDetection(
                    detection_id="sim_det_puri_02",
                    domain=DamageDomain.ROAD,
                    label="blocked_road_debris",
                    confidence=0.81,
                    x_min=610.0,
                    y_min=520.0,
                    x_max=1140.0,
                    y_max=740.0,
                    provider="roboflow_simulated",
                ),
            ],
            model_name="simulated-sample-model",
            human_review_required=False,
            created_at=_BASE_TIME + timedelta(minutes=5),
        ),
        # 2. Puri uncertain image: haze + low resolution -> requires human review
        ImageDamageAssessment(
            assessment_id="sim_assess_puri_01_b",
            media_id="sim_media_puri_01_b",
            location_code="ODI-SIM-PURI-01",
            quality=ImageQualityAssessment(
                media_id="sim_media_puri_01_b",
                status=QualityStatus.UNCERTAIN,
                issues=[QualityIssue.HAZE, QualityIssue.LOW_RESOLUTION],
                blur_score=92.0,
                haze_score=0.58,
                width=640,
                height=480,
                brightness_score=108.0,
                obstruction_score=0.22,
                requires_human_review=True,
                preserved_original_path="data/simulated_samples/sim_puri_01_haze_lane.jpg",
                notes="Simulated coastal mist and reduced resolution; tentative observations flagged for review.",
            ),
            building_damage=BuildingDamageObservation(
                observed=True,
                severity=DamageSeverityLevel.MODERATE,
                confidence=0.54,
                affected_count_estimate=3,
                indicators=["possible_roof_displacement_under_haze"],
                explanation="Simulated uncertain observation: roof deformation suspected through coastal haze.",
            ),
            road_damage=RoadDamageObservation(
                observed=False,
                severity=DamageSeverityLevel.NONE,
                confidence=0.45,
                blocked_or_impassable=False,
                indicators=["surface_visibility_degraded"],
                explanation="Simulated uncertain observation: no clear road break visible, but haze limits confidence.",
            ),
            detections=[],
            model_name="simulated-sample-model",
            human_review_required=True,
            created_at=_BASE_TIME + timedelta(minutes=6),
        ),
        # 3. Puri unusable image: severe blur + poor lighting -> NO damage assessment fabricated
        ImageDamageAssessment(
            assessment_id="sim_assess_puri_01_c",
            media_id="sim_media_puri_01_c",
            location_code="ODI-SIM-PURI-01",
            quality=ImageQualityAssessment(
                media_id="sim_media_puri_01_c",
                status=QualityStatus.UNUSABLE,
                issues=[QualityIssue.BLUR, QualityIssue.POOR_LIGHTING],
                blur_score=16.4,
                haze_score=0.41,
                width=1280,
                height=720,
                brightness_score=24.0,
                obstruction_score=0.18,
                requires_human_review=True,
                preserved_original_path="data/simulated_samples/sim_puri_01_blur_dark.jpg",
                notes="Simulated unusable capture: severe motion blur and low light.",
            ),
            building_damage=None,
            road_damage=None,
            detections=[],
            model_name=None,
            assessment_skipped_reason=(
                "Image classified as unusable (blur and poor lighting); AI damage "
                "inference withheld so poor quality is never treated as no damage."
            ),
            human_review_required=True,
            created_at=_BASE_TIME + timedelta(minutes=7),
        ),
        # 4. Kendrapara analysable image: destroyed road section + minor building damage
        ImageDamageAssessment(
            assessment_id="sim_assess_kend_02_a",
            media_id="sim_media_kend_02_a",
            location_code="ODI-SIM-KEND-02",
            quality=ImageQualityAssessment(
                media_id="sim_media_kend_02_a",
                status=QualityStatus.ANALYSABLE,
                issues=[],
                blur_score=210.5,
                haze_score=0.12,
                width=1920,
                height=1080,
                brightness_score=140.0,
                obstruction_score=0.05,
                requires_human_review=False,
                preserved_original_path="data/simulated_samples/sim_kend_02_road_cut.jpg",
                notes="Simulated clear road corridor capture.",
            ),
            building_damage=BuildingDamageObservation(
                observed=True,
                severity=DamageSeverityLevel.MINOR,
                confidence=0.77,
                affected_count_estimate=2,
                indicators=["minor_cladding_damage"],
                explanation="Simulated observation: roadside sheds show minor siding loss.",
            ),
            road_damage=RoadDamageObservation(
                observed=True,
                severity=DamageSeverityLevel.DESTROYED,
                confidence=0.92,
                blocked_or_impassable=True,
                indicators=["road_embankment_breach", "carriageway_collapse"],
                explanation="Simulated observation: approach road severed across full lane width.",
            ),
            detections=[
                BoundingBoxDetection(
                    detection_id="sim_det_kend_01",
                    domain=DamageDomain.ROAD,
                    label="road_washout_collapse",
                    confidence=0.91,
                    x_min=220.0,
                    y_min=310.0,
                    x_max=980.0,
                    y_max=690.0,
                    provider="roboflow_simulated",
                )
            ],
            model_name="simulated-sample-model",
            human_review_required=False,
            created_at=_BASE_TIME + timedelta(minutes=15),
        ),
        # 5. Kendrapara second assessment over time (video frame)
        ImageDamageAssessment(
            assessment_id="sim_assess_kend_02_b",
            media_id="sim_media_kend_02_b",
            location_code="ODI-SIM-KEND-02",
            quality=ImageQualityAssessment(
                media_id="sim_media_kend_02_b",
                status=QualityStatus.ANALYSABLE,
                issues=[],
                blur_score=152.0,
                haze_score=0.19,
                width=1280,
                height=720,
                brightness_score=126.0,
                obstruction_score=0.10,
                requires_human_review=False,
                preserved_original_path="data/simulated_samples/sim_kend_02_frame_045.jpg",
                notes="Simulated extracted video frame.",
            ),
            building_damage=BuildingDamageObservation(
                observed=True,
                severity=DamageSeverityLevel.MODERATE,
                confidence=0.80,
                affected_count_estimate=4,
                indicators=["roof_panel_loss"],
                explanation="Simulated observation: adjacent storage buildings lost partial roofing.",
            ),
            road_damage=RoadDamageObservation(
                observed=True,
                severity=DamageSeverityLevel.MAJOR,
                confidence=0.86,
                blocked_or_impassable=True,
                indicators=["culvert_shoulder_failure"],
                explanation="Simulated observation: culvert edge undermined leaving route impassable.",
            ),
            detections=[],
            model_name="simulated-sample-model",
            human_review_required=False,
            created_at=_BASE_TIME + timedelta(minutes=18),
        ),
        # 6. Balasore analysable image: clear evidence of no damage (distinct from unusable!)
        ImageDamageAssessment(
            assessment_id="sim_assess_bala_03_a",
            media_id="sim_media_bala_03_a",
            location_code="ODI-SIM-BALA-03",
            quality=ImageQualityAssessment(
                media_id="sim_media_bala_03_a",
                status=QualityStatus.ANALYSABLE,
                issues=[],
                blur_score=240.0,
                haze_score=0.09,
                width=1920,
                height=1080,
                brightness_score=148.0,
                obstruction_score=0.04,
                requires_human_review=False,
                preserved_original_path="data/simulated_samples/sim_bala_03_intact_cluster.jpg",
                notes="Simulated high-clarity post-storm verification frame.",
            ),
            building_damage=BuildingDamageObservation(
                observed=False,
                severity=DamageSeverityLevel.NONE,
                confidence=0.91,
                affected_count_estimate=0,
                indicators=[],
                explanation="Simulated observation: roofs and walls appear structurally intact in clear imagery.",
            ),
            road_damage=RoadDamageObservation(
                observed=True,
                severity=DamageSeverityLevel.MINOR,
                confidence=0.78,
                blocked_or_impassable=False,
                indicators=["minor_branch_scatter"],
                explanation="Simulated observation: light branch litter along shoulder; road remains passable.",
            ),
            detections=[],
            model_name="simulated-sample-model",
            human_review_required=False,
            created_at=_BASE_TIME + timedelta(minutes=24),
        ),
        # 7. Ganjam unusable image: heavy cloud/tree obstruction + haze -> NO damage fields
        ImageDamageAssessment(
            assessment_id="sim_assess_ganj_04_a",
            media_id="sim_media_ganj_04_a",
            location_code="ODI-SIM-GANJ-04",
            quality=ImageQualityAssessment(
                media_id="sim_media_ganj_04_a",
                status=QualityStatus.UNUSABLE,
                issues=[QualityIssue.OBSTRUCTION, QualityIssue.HAZE],
                blur_score=64.0,
                haze_score=0.84,
                width=1024,
                height=768,
                brightness_score=95.0,
                obstruction_score=0.78,
                requires_human_review=True,
                preserved_original_path="data/simulated_samples/sim_ganj_04_unusable_cloud.jpg",
                notes="Simulated unusable image: dense cloud/foliage obstruction exceeds threshold.",
            ),
            building_damage=None,
            road_damage=None,
            detections=[],
            model_name=None,
            assessment_skipped_reason=(
                "Image unusable due to heavy obstruction and haze; damage cannot be "
                "assessed and zero damage must not be assumed."
            ),
            human_review_required=True,
            created_at=_BASE_TIME + timedelta(minutes=34),
        ),
    ]

    # Severity snapshots (two snapshots for ODI-SIM-PURI-01 to demonstrate multiple assessments over time)
    severity_snapshots = [
        SimulatedSeveritySnapshot(
            severity_assessment_id="sim_sev_puri_01_t1",
            location_code="ODI-SIM-PURI-01",
            score=DamageSeverityScore(
                building_severity_score=75.0,
                road_severity_score=50.0,
                combined_damage_severity=63.75,
                analysable_image_count=1,
                uncertain_image_count=0,
                unusable_image_count=0,
                explanation="Simulated initial severity snapshot from first analysable image.",
            ),
            assessed_at=_BASE_TIME + timedelta(minutes=6),
        ),
        SimulatedSeveritySnapshot(
            severity_assessment_id="sim_sev_puri_01_t2",
            location_code="ODI-SIM-PURI-01",
            score=DamageSeverityScore(
                building_severity_score=68.0,
                road_severity_score=44.0,
                combined_damage_severity=57.2,
                analysable_image_count=1,
                uncertain_image_count=1,
                unusable_image_count=1,
                explanation=(
                    "Simulated updated severity across 1 analysable and 1 uncertain image; "
                    "1 unusable image excluded from numeric severity and flagged for review."
                ),
            ),
            assessed_at=_BASE_TIME + timedelta(minutes=8),
        ),
        SimulatedSeveritySnapshot(
            severity_assessment_id="sim_sev_kend_02_t1",
            location_code="ODI-SIM-KEND-02",
            score=DamageSeverityScore(
                building_severity_score=37.5,
                road_severity_score=87.5,
                combined_damage_severity=60.0,
                analysable_image_count=2,
                uncertain_image_count=0,
                unusable_image_count=0,
                explanation="Simulated severity showing severe road disruption and minor-to-moderate building damage.",
            ),
            assessed_at=_BASE_TIME + timedelta(minutes=19),
        ),
        SimulatedSeveritySnapshot(
            severity_assessment_id="sim_sev_bala_03_t1",
            location_code="ODI-SIM-BALA-03",
            score=DamageSeverityScore(
                building_severity_score=0.0,
                road_severity_score=20.0,
                combined_damage_severity=9.0,
                analysable_image_count=1,
                uncertain_image_count=0,
                unusable_image_count=0,
                explanation="Simulated low severity from clear imagery (no building damage, minor road debris).",
            ),
            assessed_at=_BASE_TIME + timedelta(minutes=25),
        ),
        SimulatedSeveritySnapshot(
            severity_assessment_id="sim_sev_ganj_04_t1",
            location_code="ODI-SIM-GANJ-04",
            score=DamageSeverityScore(
                building_severity_score=None,
                road_severity_score=None,
                combined_damage_severity=None,
                analysable_image_count=0,
                uncertain_image_count=0,
                unusable_image_count=1,
                explanation="All available imagery is unusable; damage severity withheld rather than assumed zero.",
            ),
            assessed_at=_BASE_TIME + timedelta(minutes=35),
        ),
    ]

    # Relief priority snapshots (kept strictly separate from raw damage severity)
    priority_snapshots = [
        SimulatedPrioritySnapshot(
            priority_assessment_id="sim_pri_puri_01_t1",
            location_code="ODI-SIM-PURI-01",
            severity_assessment_id="sim_sev_puri_01_t1",
            score=ReliefPriorityScore(
                priority_score=71.0,
                priority_tier=ReliefPriorityTier.HIGH,
                weights_used=weights_dict,
                explanation="Simulated initial relief priority before uncertain/unusable imagery review flags.",
            ),
            assessed_at=_BASE_TIME + timedelta(minutes=6),
        ),
        SimulatedPrioritySnapshot(
            priority_assessment_id="sim_pri_puri_01_t2",
            location_code="ODI-SIM-PURI-01",
            severity_assessment_id="sim_sev_puri_01_t2",
            score=ReliefPriorityScore(
                priority_score=79.5,
                priority_tier=ReliefPriorityTier.CRITICAL,
                weights_used=weights_dict,
                explanation=(
                    "Simulated critical relief priority: major roof loss, blocked access lane, "
                    "and pending uncertain/unusable imagery requiring verification."
                ),
            ),
            assessed_at=_BASE_TIME + timedelta(minutes=8),
        ),
        SimulatedPrioritySnapshot(
            priority_assessment_id="sim_pri_kend_02_t1",
            location_code="ODI-SIM-KEND-02",
            severity_assessment_id="sim_sev_kend_02_t1",
            score=ReliefPriorityScore(
                priority_score=74.0,
                priority_tier=ReliefPriorityTier.HIGH,
                weights_used=weights_dict,
                explanation="Simulated high relief priority driven by impassable severed access road.",
            ),
            assessed_at=_BASE_TIME + timedelta(minutes=19),
        ),
        SimulatedPrioritySnapshot(
            priority_assessment_id="sim_pri_bala_03_t1",
            location_code="ODI-SIM-BALA-03",
            severity_assessment_id="sim_sev_bala_03_t1",
            score=ReliefPriorityScore(
                priority_score=12.0,
                priority_tier=ReliefPriorityTier.LOW,
                weights_used=weights_dict,
                explanation="Simulated low relief priority: structures intact and corridor passable.",
            ),
            assessed_at=_BASE_TIME + timedelta(minutes=25),
        ),
        SimulatedPrioritySnapshot(
            priority_assessment_id="sim_pri_ganj_04_t1",
            location_code="ODI-SIM-GANJ-04",
            severity_assessment_id="sim_sev_ganj_04_t1",
            score=ReliefPriorityScore(
                priority_score=None,
                priority_tier=ReliefPriorityTier.INSUFFICIENT_DATA,
                weights_used=weights_dict,
                explanation="Insufficient analysable imagery; manual re-capture or human review required.",
            ),
            assessed_at=_BASE_TIME + timedelta(minutes=35),
        ),
    ]

    verifications = [
        HumanVerificationRecord(
            verification_id="sim_ver_puri_01_a",
            media_id="sim_media_puri_01_a",
            assessment_id="sim_assess_puri_01_a",
            location_code="ODI-SIM-PURI-01",
            status=VerificationStatus.APPROVED,
            reviewer_name="Simulated Reviewer A",
            notes="Simulated approval: building and road findings match visible roof loss and debris.",
            original_image_path="data/simulated_samples/sim_puri_01_roofs_road.jpg",
            reviewed_at=_BASE_TIME + timedelta(minutes=40),
        ),
        HumanVerificationRecord(
            verification_id="sim_ver_puri_01_b",
            media_id="sim_media_puri_01_b",
            assessment_id="sim_assess_puri_01_b",
            location_code="ODI-SIM-PURI-01",
            status=VerificationStatus.OVERRIDDEN,
            reviewer_name="Simulated Reviewer A",
            building_severity_override=DamageSeverityLevel.MAJOR,
            road_severity_override=DamageSeverityLevel.MINOR,
            notes="Simulated human override on hazy frame after inspecting preserved original file.",
            original_image_path="data/simulated_samples/sim_puri_01_haze_lane.jpg",
            reviewed_at=_BASE_TIME + timedelta(minutes=45),
        ),
        HumanVerificationRecord(
            verification_id="sim_ver_puri_01_c",
            media_id="sim_media_puri_01_c",
            assessment_id="sim_assess_puri_01_c",
            location_code="ODI-SIM-PURI-01",
            status=VerificationStatus.REJECTED_UNUSABLE,
            reviewer_name="Simulated Reviewer B",
            notes="Simulated confirmation that frame is unusable; requested fresh aerial pass.",
            original_image_path="data/simulated_samples/sim_puri_01_blur_dark.jpg",
            reviewed_at=_BASE_TIME + timedelta(minutes=48),
        ),
        HumanVerificationRecord(
            verification_id="sim_ver_ganj_04_a",
            media_id="sim_media_ganj_04_a",
            assessment_id="sim_assess_ganj_04_a",
            location_code="ODI-SIM-GANJ-04",
            status=VerificationStatus.PENDING_REVIEW,
            reviewer_name="Unassigned Queue",
            notes="Simulated queue item: unusable cloud-obstructed capture awaiting human triage.",
            original_image_path="data/simulated_samples/sim_ganj_04_unusable_cloud.jpg",
            reviewed_at=_BASE_TIME + timedelta(minutes=50),
        ),
    ]

    return SimulatedDataset(
        locations=list(SIMULATED_LOCATIONS),
        media_records=media_records,
        image_assessments=image_assessments,
        severity_snapshots=severity_snapshots,
        priority_snapshots=priority_snapshots,
        verifications=verifications,
    )


def seed_simulated_sample_data(
    db_path: Path | str | None = None,
    *,
    config: AppConfig | None = None,
) -> SeedSummary:
    """Idempotently seed simulated Odisha sample data without touching uploaded records.

    Safe to run multiple times: existing simulated records are skipped rather than
    duplicated, and any colliding `DataOrigin.UPLOADED` record is left untouched.
    """
    resolved_db = init_database(db_path=db_path, config=config)
    dataset = build_simulated_dataset()
    summary = SeedSummary(db_path=resolved_db)

    protected_locations: set[str] = set()
    for loc in dataset.locations:
        existing_loc = get_location(loc.location_code, resolved_db)
        if existing_loc is not None:
            if existing_loc.origin == DataOrigin.UPLOADED:
                protected_locations.add(loc.location_code)
                summary.protected_uploaded_conflicts.append(
                    f"location:{loc.location_code}"
                )
            else:
                summary.skipped_locations += 1
            continue
        save_location(loc, resolved_db)
        summary.inserted_locations += 1

    protected_media: set[str] = set()
    for media in dataset.media_records:
        if media.location_code in protected_locations:
            continue
        existing_media = get_media_record(media.media_id, resolved_db)
        if existing_media is not None:
            if existing_media.origin == DataOrigin.UPLOADED:
                protected_media.add(media.media_id)
                summary.protected_uploaded_conflicts.append(f"media:{media.media_id}")
            else:
                summary.skipped_media += 1
            continue
        save_media_record(media, resolved_db)
        summary.inserted_media += 1

    for assessment in dataset.image_assessments:
        if (
            assessment.location_code in protected_locations
            or assessment.media_id in protected_media
        ):
            continue
        if get_image_assessment(assessment.assessment_id, resolved_db) is not None:
            summary.skipped_assessments += 1
            continue
        save_image_assessment(
            assessment, resolved_db, origin=DataOrigin.SIMULATED
        )
        summary.inserted_assessments += 1

    for snap in dataset.severity_snapshots:
        if snap.location_code in protected_locations:
            continue
        try:
            save_damage_severity_assessment(
                snap.location_code,
                snap.score,
                resolved_db,
                severity_assessment_id=snap.severity_assessment_id,
                assessed_at=snap.assessed_at,
                origin=DataOrigin.SIMULATED,
            )
            summary.inserted_severity_snapshots += 1
        except OverwriteProtectionError:
            pass

    for snap in dataset.priority_snapshots:
        if snap.location_code in protected_locations:
            continue
        try:
            save_relief_priority_assessment(
                snap.location_code,
                snap.score,
                resolved_db,
                priority_assessment_id=snap.priority_assessment_id,
                severity_assessment_id=snap.severity_assessment_id,
                assessed_at=snap.assessed_at,
                origin=DataOrigin.SIMULATED,
            )
            summary.inserted_priority_snapshots += 1
        except OverwriteProtectionError:
            pass

    for ver in dataset.verifications:
        if (
            ver.location_code in protected_locations
            or ver.media_id in protected_media
        ):
            continue
        if get_human_verification(ver.verification_id, resolved_db) is not None:
            summary.skipped_verifications += 1
            continue
        save_human_verification(ver, resolved_db, origin=DataOrigin.SIMULATED)
        summary.inserted_verifications += 1

    return summary
