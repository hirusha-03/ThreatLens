
"""Synthetic behavioral cybersecurity dataset generator for ThreatLens.

This module creates enterprise-style telemetry with correlated user behavior,
multiple attack classes, temporal realism, derived risk features, and export
support for CSV, JSON, and Parquet.

Units:
- session_duration: seconds
- session_idle_time: seconds
- request_frequency: requests per minute
- bytes_sent / bytes_received: bytes per session
- geo_distance_from_last_login: kilometers
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from faker import Faker


# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------

SEED = 42
DEFAULT_ROWS = 10000
DEFAULT_DAYS_BACK = 90
DEFAULT_ATTACK_RATE = 0.18
DEFAULT_OUTPUT_NAME = "synthetic_behavioral_intrusion_dataset"

PROTOCOLS = ["TCP", "UDP", "ICMP"]
ENCRYPTIONS = ["TLS1.3", "TLS1.2", "None"]
NORMAL_BROWSERS = ["Chrome", "Edge", "Firefox", "Safari", "Brave", "Unknown"]
ATTACK_BROWSERS = ["Chrome", "HeadlessChrome", "Unknown", "curl", "PowerShell", "Edge"]
OPERATING_SYSTEMS = ["Windows 11", "Windows 10", "macOS", "Ubuntu", "Linux", "iOS", "Android"]

DEPARTMENTS = ["Engineering", "Finance", "HR", "Sales", "Operations", "Security", "IT", "Executive"]
PRIVILEGE_MAP = {
    0: "standard",
    1: "elevated",
    2: "admin",
    3: "service",
}

ATTACK_TYPES = [
    "normal",
    "brute_force",
    "credential_stuffing",
    "insider_threat",
    "bot_activity",
    "privilege_escalation",
    "phishing_session",
    "malware_activity",
]

ATTACK_WEIGHTS = {
    "brute_force": 0.18,
    "credential_stuffing": 0.16,
    "insider_threat": 0.11,
    "bot_activity": 0.17,
    "privilege_escalation": 0.13,
    "phishing_session": 0.15,
    "malware_activity": 0.10,
}

CITY_POOL = [
    ("New York", "US", 40.7128, -74.0060),
    ("Chicago", "US", 41.8781, -87.6298),
    ("Dallas", "US", 32.7767, -96.7970),
    ("Seattle", "US", 47.6062, -122.3321),
    ("San Francisco", "US", 37.7749, -122.4194),
    ("Toronto", "CA", 43.6532, -79.3832),
    ("London", "UK", 51.5074, -0.1278),
    ("Dublin", "IE", 53.3498, -6.2603),
    ("Berlin", "DE", 52.5200, 13.4050),
    ("Paris", "FR", 48.8566, 2.3522),
    ("Amsterdam", "NL", 52.3676, 4.9041),
    ("Singapore", "SG", 1.3521, 103.8198),
    ("Sydney", "AU", -33.8688, 151.2093),
    ("Tokyo", "JP", 35.6762, 139.6503),
    ("Bangalore", "IN", 12.9716, 77.5946),
    ("Dubai", "AE", 25.2048, 55.2708),
    ("São Paulo", "BR", -23.5505, -46.6333),
    ("Johannesburg", "ZA", -26.2041, 28.0473),
]

DESTINATION_POOLS = {
    "normal": [
        "10.20.1.10",
        "10.20.1.20",
        "10.20.2.15",
        "10.20.3.25",
        "10.20.4.30",
    ],
    "sensitive": [
        "10.30.10.11",
        "10.30.10.12",
        "10.30.11.15",
        "10.30.12.20",
    ],
    "external_c2": [
        "203.0.113.40",
        "203.0.113.41",
        "198.51.100.22",
        "198.51.100.23",
    ],
}

MALICIOUS_IP_POOL = [
    "185.199.110.1",
    "185.199.110.2",
    "185.199.110.3",
    "185.199.110.4",
    "45.83.64.11",
    "45.83.64.12",
    "91.204.209.18",
    "91.204.209.19",
    "146.70.16.5",
    "146.70.16.6",
]


@dataclass(frozen=True)
class DatasetConfig:
    """Configuration for synthetic dataset generation."""

    rows: int = DEFAULT_ROWS
    seed: int = SEED
    days_back: int = DEFAULT_DAYS_BACK
    attack_rate: float = DEFAULT_ATTACK_RATE
    output_dir: Path = field(default_factory=lambda: Path(__file__).resolve().parent)
    output_name: str = DEFAULT_OUTPUT_NAME
    num_users: int | None = None
    export_formats: Tuple[str, ...] = ("csv", "json", "parquet")


@dataclass
class UserProfile:
    """Static and semi-static user identity attributes."""

    user_id: str
    department: str
    privilege_level: int
    account_age_days: int
    mfa_enabled: bool
    home_city: str
    home_country: str
    home_lat: float
    home_lon: float
    base_source_ip: str
    device_id: str
    operating_system: str
    preferred_browser: str
    device_trust_score: float
    base_session_duration: float
    base_login_attempts: float
    base_request_frequency: float
    base_bytes_sent: int
    base_bytes_received: int
    usual_login_hours: List[int]
    weekend_bias: float
    weekday_bias: float
    is_targeted: bool


def set_seeds(seed: int) -> Tuple[random.Random, np.random.Generator, Faker]:
    """Seed all pseudo-random sources for reproducibility."""

    random.seed(seed)
    np.random.seed(seed)
    fake = Faker()
    Faker.seed(seed)
    fake.seed_instance(seed)
    return random.Random(seed), np.random.default_rng(seed), fake


def clamp(value: float, lower: float, upper: float) -> float:
    return max(lower, min(upper, value))


def weighted_choice(rng: np.random.Generator, items: Sequence[str], weights: Sequence[float]) -> str:
    weights_array = np.array(weights, dtype=float)
    weights_array = weights_array / weights_array.sum()
    return str(rng.choice(list(items), p=weights_array))


def weighted_int(rng: np.random.Generator, low: int, high: int, mean: float, std: float) -> int:
    value = int(round(rng.normal(mean, std)))
    return int(clamp(value, low, high))


def generate_ip(rng: np.random.Generator, private: bool = False) -> str:
    """Generate a realistic-looking IP address."""

    if private:
        range_choice = rng.choice(["10", "172", "192"])
        if range_choice == "10":
            return f"10.{rng.integers(0, 256)}.{rng.integers(0, 256)}.{rng.integers(1, 255)}"
        if range_choice == "172":
            return f"172.{rng.integers(16, 32)}.{rng.integers(0, 256)}.{rng.integers(1, 255)}"
        return f"192.168.{rng.integers(0, 256)}.{rng.integers(1, 255)}"

    first = int(rng.integers(1, 223))
    if first in {10, 127, 169, 172, 192, 224}:
        first = 52
    second = int(rng.integers(0, 256))
    third = int(rng.integers(0, 256))
    fourth = int(rng.integers(1, 255))
    return f"{first}.{second}.{third}.{fourth}"


def haversine_distance_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Calculate great-circle distance between two geo points."""

    radius_km = 6371.0
    phi1 = np.radians(lat1)
    phi2 = np.radians(lat2)
    d_phi = np.radians(lat2 - lat1)
    d_lambda = np.radians(lon2 - lon1)
    a = np.sin(d_phi / 2) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(d_lambda / 2) ** 2
    return float(2 * radius_km * np.arctan2(np.sqrt(a), np.sqrt(1 - a)))


def build_user_profiles(config: DatasetConfig, rng: np.random.Generator) -> List[UserProfile]:
    """Create stable enterprise users with different behavioral baselines."""

    num_users = config.num_users or max(120, config.rows // 25)
    profiles: List[UserProfile] = []

    for index in range(num_users):
        department = weighted_choice(
            rng,
            DEPARTMENTS,
            [0.18, 0.12, 0.10, 0.16, 0.12, 0.09, 0.17, 0.06],
        )

        if department == "Security":
            privilege_level = 2
        elif department in {"IT", "Engineering"}:
            privilege_level = int(rng.choice([0, 1, 2], p=[0.45, 0.40, 0.15]))
        elif department == "Executive":
            privilege_level = int(rng.choice([1, 2], p=[0.35, 0.65]))
        elif department == "Finance":
            privilege_level = int(rng.choice([0, 1], p=[0.80, 0.20]))
        else:
            privilege_level = int(rng.choice([0, 1, 2, 3], p=[0.70, 0.20, 0.07, 0.03]))

        city, country, lat, lon = CITY_POOL[int(rng.integers(0, len(CITY_POOL)))]
        account_age = int(clamp(rng.lognormal(mean=5.3, sigma=0.65), 7, 3650))
        mfa_enabled = bool(rng.random() < (0.96 if privilege_level >= 2 else 0.84))
        device_trust = float(clamp(rng.normal(0.82 if privilege_level < 2 else 0.88, 0.09), 0.25, 0.99))
        operating_system = weighted_choice(
            rng,
            OPERATING_SYSTEMS,
            [0.38, 0.28, 0.10, 0.06, 0.05, 0.06, 0.07],
        )
        preferred_browser = weighted_choice(
            rng,
            NORMAL_BROWSERS[:-1],
            [0.42, 0.25, 0.16, 0.08, 0.09],
        )
        base_source_ip = generate_ip(rng, private=bool(rng.random() < 0.18))
        device_id = f"DEV-{index + 1:05d}-{int(rng.integers(1000, 9999))}"

        business_hours = list(range(8, 18))
        early_shift = list(range(6, 9))
        late_shift = list(range(18, 23))
        usual_hours = list(rng.choice(business_hours, size=int(rng.integers(3, 6)), replace=False))
        if rng.random() < 0.22:
            usual_hours = sorted(set(usual_hours + list(rng.choice(early_shift + late_shift, size=1, replace=False).tolist())))
        usual_hours = sorted(set(int(hour) for hour in usual_hours))

        base_session_duration = float(
            clamp(
                rng.lognormal(mean=8.0 if privilege_level >= 1 else 7.5, sigma=0.45),
                900,
                18000,
            )
        )
        if privilege_level >= 2:
            base_session_duration *= 1.25

        base_login_attempts = float(clamp(rng.normal(1.8 if privilege_level < 2 else 1.2, 0.7), 1, 6))
        base_request_frequency = float(clamp(rng.normal(7.0 if privilege_level < 2 else 5.0, 2.0), 1.0, 18.0))
        base_bytes_sent = int(clamp(rng.lognormal(mean=10.5, sigma=0.55), 2_000, 3_000_000))
        base_bytes_received = int(clamp(rng.lognormal(mean=11.0, sigma=0.60), 4_000, 6_000_000))
        weekend_bias = float(clamp(rng.normal(0.12 if privilege_level < 2 else 0.18, 0.06), 0.02, 0.38))
        weekday_bias = float(clamp(1.0 - weekend_bias, 0.62, 0.98))
        is_targeted = bool(rng.random() < 0.16)

        profiles.append(
            UserProfile(
                user_id=f"user_{index + 1:05d}",
                department=department,
                privilege_level=privilege_level,
                account_age_days=account_age,
                mfa_enabled=mfa_enabled,
                home_city=city,
                home_country=country,
                home_lat=lat,
                home_lon=lon,
                base_source_ip=base_source_ip,
                device_id=device_id,
                operating_system=operating_system,
                preferred_browser=preferred_browser,
                device_trust_score=device_trust,
                base_session_duration=base_session_duration,
                base_login_attempts=base_login_attempts,
                base_request_frequency=base_request_frequency,
                base_bytes_sent=base_bytes_sent,
                base_bytes_received=base_bytes_received,
                usual_login_hours=usual_hours,
                weekend_bias=weekend_bias,
                weekday_bias=weekday_bias,
                is_targeted=is_targeted,
            )
        )

    return profiles


def sample_session_day(config: DatasetConfig, profile: UserProfile, rng: np.random.Generator) -> datetime:
    """Sample a business-realistic day within the generation window."""

    now = datetime.now()
    start = now - timedelta(days=config.days_back)
    day_index = int(rng.integers(0, config.days_back + 1))
    return start + timedelta(days=day_index)


def sample_login_hour(profile: UserProfile, attack_type: str, rng: np.random.Generator) -> int:
    """Pick a login hour with normal-user consistency or attack-driven drift."""

    if attack_type == "normal":
        if rng.random() < 0.82:
            return int(rng.choice(profile.usual_login_hours))
        return int(rng.choice(list(range(0, 24))))

    if attack_type in {"brute_force", "credential_stuffing", "bot_activity"}:
        weights = np.array([0.08] * 6 + [0.04] * 6 + [0.04] * 6 + [0.08] * 6, dtype=float)
        weights = weights / weights.sum()
        return int(rng.choice(list(range(0, 24)), p=weights))

    if attack_type in {"phishing_session", "malware_activity"}:
        weights = np.array([0.06] * 6 + [0.05] * 6 + [0.06] * 6 + [0.05] * 6, dtype=float)
        weights = weights / weights.sum()
        return int(rng.choice(list(range(0, 24)), p=weights))

    return int(rng.choice(list(range(0, 24))))


def sample_attack_type(profile: UserProfile, rng: np.random.Generator, attack_rate: float) -> str:
    """Choose attack type using subtle, context-aware probabilities."""

    if rng.random() > attack_rate:
        return "normal"

    weights = ATTACK_WEIGHTS.copy()

    if profile.privilege_level >= 2:
        weights["insider_threat"] *= 1.8
        weights["privilege_escalation"] *= 1.6

    if not profile.mfa_enabled:
        weights["brute_force"] *= 1.4
        weights["credential_stuffing"] *= 1.4

    if profile.account_age_days < 180:
        weights["phishing_session"] *= 1.3
        weights["credential_stuffing"] *= 1.2

    if profile.device_trust_score < 0.6:
        weights["malware_activity"] *= 1.5
        weights["bot_activity"] *= 1.4

    if profile.is_targeted:
        weights["phishing_session"] *= 1.25
        weights["insider_threat"] *= 1.15

    attack_names = list(weights.keys())
    attack_probs = np.array(list(weights.values()), dtype=float)
    attack_probs = attack_probs / attack_probs.sum()
    return str(rng.choice(attack_names, p=attack_probs))


def sample_geo_for_event(
    profile: UserProfile,
    attack_type: str,
    last_geo: Tuple[float, float] | None,
    last_timestamp: datetime | None,
    timestamp: datetime,
    rng: np.random.Generator,
) -> Tuple[str, str, float, float, float, int]:
    """Sample a location and calculate travel distance from the previous login."""

    if attack_type == "normal":
        if rng.random() < 0.80:
            city, country, lat, lon = profile.home_city, profile.home_country, profile.home_lat, profile.home_lon
        else:
            city, country, lat, lon = CITY_POOL[int(rng.integers(0, len(CITY_POOL)))]
    elif attack_type in {"phishing_session", "credential_stuffing", "malware_activity"} and rng.random() < 0.72:
        city, country, lat, lon = CITY_POOL[int(rng.integers(0, len(CITY_POOL)))]
    elif attack_type == "insider_threat" and rng.random() < 0.70:
        city, country, lat, lon = profile.home_city, profile.home_country, profile.home_lat, profile.home_lon
    else:
        city, country, lat, lon = CITY_POOL[int(rng.integers(0, len(CITY_POOL)))]

    distance_km = 0.0
    impossible_travel = 0
    if last_geo is not None and last_timestamp is not None:
        distance_km = haversine_distance_km(last_geo[0], last_geo[1], lat, lon)
        travel_hours = max((timestamp - last_timestamp).total_seconds() / 3600.0, 0.1)
        if distance_km > 800 and travel_hours < 12:
            impossible_travel = 1

    return city, country, lat, lon, distance_km, impossible_travel


def sample_source_ip(profile: UserProfile, attack_type: str, vpn_used: bool, rng: np.random.Generator) -> Tuple[str, bool, float]:
    """Pick source IP and reputation score with malicious IPs rated highly."""

    known_malicious_ip = False

    if attack_type == "normal":
        if vpn_used:
            source_ip = generate_ip(rng, private=True)
            ip_reputation_score = float(clamp(rng.normal(0.18, 0.10), 0.0, 0.45))
        else:
            source_ip = profile.base_source_ip if rng.random() < 0.84 else generate_ip(rng, private=False)
            ip_reputation_score = float(clamp(rng.normal(0.15, 0.12), 0.0, 0.48))
    elif attack_type in {"brute_force", "credential_stuffing", "bot_activity"}:
        source_ip = str(rng.choice(MALICIOUS_IP_POOL if rng.random() < 0.72 else DESTINATION_POOLS["external_c2"]))
        known_malicious_ip = source_ip in MALICIOUS_IP_POOL
        ip_reputation_score = float(clamp(rng.normal(0.84, 0.09), 0.65, 0.99))
    elif attack_type == "malware_activity":
        source_ip = str(rng.choice(MALICIOUS_IP_POOL))
        known_malicious_ip = True
        ip_reputation_score = float(clamp(rng.normal(0.91, 0.05), 0.78, 0.99))
    elif attack_type == "phishing_session":
        source_ip = profile.base_source_ip if rng.random() < 0.35 else generate_ip(rng, private=False)
        ip_reputation_score = float(clamp(rng.normal(0.62, 0.15), 0.25, 0.96))
    elif attack_type == "privilege_escalation":
        source_ip = profile.base_source_ip if rng.random() < 0.62 else generate_ip(rng, private=False)
        ip_reputation_score = float(clamp(rng.normal(0.58, 0.14), 0.22, 0.92))
    else:  # insider_threat
        source_ip = profile.base_source_ip if rng.random() < 0.78 else generate_ip(rng, private=bool(rng.random() < 0.35))
        ip_reputation_score = float(clamp(rng.normal(0.33, 0.12), 0.05, 0.70))

    return source_ip, known_malicious_ip, round(ip_reputation_score, 2)


def sample_destination_ip(attack_type: str, profile: UserProfile, rng: np.random.Generator) -> str:
    """Choose an application or sensitive destination based on the session."""

    if attack_type in {"insider_threat", "privilege_escalation"} and profile.privilege_level >= 1:
        return str(rng.choice(DESTINATION_POOLS["sensitive"]))
    if attack_type == "malware_activity":
        return str(rng.choice(DESTINATION_POOLS["external_c2"]))
    if attack_type in {"brute_force", "credential_stuffing"}:
        return str(rng.choice(DESTINATION_POOLS["normal"]))
    if attack_type == "bot_activity":
        return str(rng.choice(DESTINATION_POOLS["normal"] + DESTINATION_POOLS["external_c2"]))
    return str(rng.choice(DESTINATION_POOLS["normal"] + DESTINATION_POOLS["sensitive"]))


def sample_protocol(attack_type: str, rng: np.random.Generator) -> str:
    if attack_type == "normal":
        return weighted_choice(rng, PROTOCOLS, [0.72, 0.18, 0.10])
    if attack_type == "bot_activity":
        return weighted_choice(rng, PROTOCOLS, [0.54, 0.35, 0.11])
    return weighted_choice(rng, PROTOCOLS, [0.80, 0.15, 0.05])


def sample_encryption(attack_type: str, vpn_used: bool, rng: np.random.Generator) -> str:
    if attack_type == "normal":
        return weighted_choice(rng, ENCRYPTIONS, [0.56, 0.34, 0.10 if not vpn_used else 0.04])
    if attack_type in {"brute_force", "credential_stuffing", "malware_activity", "bot_activity"}:
        return weighted_choice(rng, ENCRYPTIONS, [0.20, 0.25, 0.55])
    if attack_type == "phishing_session":
        return weighted_choice(rng, ENCRYPTIONS, [0.42, 0.30, 0.28])
    return weighted_choice(rng, ENCRYPTIONS, [0.38, 0.30, 0.32])


def sample_browser(attack_type: str, profile: UserProfile, rng: np.random.Generator) -> str:
    if attack_type == "normal":
        return profile.preferred_browser if rng.random() < 0.84 else weighted_choice(rng, NORMAL_BROWSERS, [0.40, 0.22, 0.14, 0.08, 0.10, 0.06])
    if attack_type in {"bot_activity", "malware_activity"}:
        return weighted_choice(rng, ATTACK_BROWSERS, [0.18, 0.30, 0.10, 0.18, 0.14, 0.10])
    if attack_type in {"brute_force", "credential_stuffing"}:
        return weighted_choice(rng, ATTACK_BROWSERS, [0.22, 0.26, 0.18, 0.16, 0.10, 0.08])
    return weighted_choice(rng, NORMAL_BROWSERS + ["HeadlessChrome"], [0.22, 0.14, 0.10, 0.06, 0.08, 0.20, 0.20])


def sample_operating_system(attack_type: str, profile: UserProfile, rng: np.random.Generator) -> str:
    if attack_type == "normal":
        return profile.operating_system if rng.random() < 0.90 else weighted_choice(rng, OPERATING_SYSTEMS, [0.36, 0.28, 0.10, 0.07, 0.06, 0.06, 0.07])
    if attack_type in {"bot_activity", "malware_activity"}:
        return weighted_choice(rng, ["Linux", "Ubuntu", "Windows 10", "Windows 11", "Unknown"], [0.34, 0.20, 0.18, 0.10, 0.18])
    return weighted_choice(rng, OPERATING_SYSTEMS, [0.28, 0.24, 0.12, 0.12, 0.06, 0.08, 0.10])


def sample_vpn_usage(profile: UserProfile, attack_type: str, rng: np.random.Generator) -> bool:
    base_rate = 0.14 if profile.privilege_level < 2 else 0.22
    if attack_type in {"phishing_session", "credential_stuffing", "malware_activity"}:
        base_rate += 0.18
    if attack_type == "insider_threat":
        base_rate += 0.08
    if attack_type == "normal" and profile.department == "Executive":
        base_rate += 0.06
    return bool(rng.random() < clamp(base_rate, 0.05, 0.72))


def sample_login_metrics(profile: UserProfile, attack_type: str, rng: np.random.Generator) -> Tuple[int, int, int, float]:
    """Login attempts, failed logins, failed MFA attempts, and session duration."""

    if attack_type == "normal":
        login_attempts = int(clamp(rng.poisson(profile.base_login_attempts), 1, 5))
        failed_logins = int(clamp(rng.poisson(0.35 if profile.mfa_enabled else 0.60), 0, 3))
        failed_mfa_attempts = int(clamp(rng.poisson(0.12 if profile.mfa_enabled else 0.0), 0, 2))
        duration = float(clamp(rng.normal(profile.base_session_duration, profile.base_session_duration * 0.20), 300, 28800))
    elif attack_type == "brute_force":
        login_attempts = int(clamp(rng.poisson(11), 5, 28))
        failed_logins = int(clamp(rng.poisson(8), 4, 22))
        failed_mfa_attempts = int(clamp(rng.poisson(2) if profile.mfa_enabled else 0, 0, 6))
        duration = float(clamp(rng.normal(900, 450), 120, 7200))
    elif attack_type == "credential_stuffing":
        login_attempts = int(clamp(rng.poisson(8), 4, 20))
        failed_logins = int(clamp(rng.poisson(5), 2, 16))
        failed_mfa_attempts = int(clamp(rng.poisson(1) if profile.mfa_enabled else 0, 0, 4))
        duration = float(clamp(rng.normal(1500, 600), 180, 9000))
    elif attack_type == "bot_activity":
        login_attempts = int(clamp(rng.poisson(4), 1, 12))
        failed_logins = int(clamp(rng.poisson(2), 0, 8))
        failed_mfa_attempts = int(clamp(rng.poisson(0.3) if profile.mfa_enabled else 0, 0, 2))
        duration = float(clamp(rng.normal(750, 350), 60, 5400))
    elif attack_type == "privilege_escalation":
        login_attempts = int(clamp(rng.poisson(3), 1, 8))
        failed_logins = int(clamp(rng.poisson(2), 0, 6))
        failed_mfa_attempts = int(clamp(rng.poisson(2) if profile.mfa_enabled else 0, 0, 6))
        duration = float(clamp(rng.normal(profile.base_session_duration * 1.15, profile.base_session_duration * 0.25), 600, 21600))
    elif attack_type == "phishing_session":
        login_attempts = int(clamp(rng.poisson(3), 1, 9))
        failed_logins = int(clamp(rng.poisson(1.5), 0, 5))
        failed_mfa_attempts = int(clamp(rng.poisson(3) if profile.mfa_enabled else 0, 0, 8))
        duration = float(clamp(rng.normal(1800, 800), 240, 14400))
    else:  # malware_activity / insider_threat
        login_attempts = int(clamp(rng.poisson(2 if attack_type == "insider_threat" else 4), 1, 10))
        failed_logins = int(clamp(rng.poisson(1 if attack_type == "insider_threat" else 2), 0, 8))
        failed_mfa_attempts = int(clamp(rng.poisson(0.5) if profile.mfa_enabled else 0, 0, 4))
        duration = float(clamp(rng.normal(profile.base_session_duration * (1.30 if attack_type == "insider_threat" else 0.80), profile.base_session_duration * 0.28), 240, 28800))

    return login_attempts, failed_logins, failed_mfa_attempts, duration


def sample_session_activity(
    profile: UserProfile,
    attack_type: str,
    session_duration: float,
    rng: np.random.Generator,
) -> Tuple[float, int, int, int]:
    """Generate request rate, bytes, and idle time with attack-aware scaling."""

    duration_minutes = max(session_duration / 60.0, 1.0)
    if attack_type == "normal":
        request_frequency = float(clamp(rng.normal(profile.base_request_frequency, 2.2), 1.0, 22.0))
        bytes_sent = int(clamp(rng.normal(profile.base_bytes_sent, profile.base_bytes_sent * 0.30), 900, 8_000_000))
        bytes_received = int(clamp(rng.normal(profile.base_bytes_received, profile.base_bytes_received * 0.35), 1_500, 12_000_000))
        session_idle_time = int(clamp(rng.normal(session_duration * 0.12, session_duration * 0.08), 10, 7200))
    elif attack_type in {"brute_force", "credential_stuffing"}:
        request_frequency = float(clamp(rng.normal(24.0, 6.0), 10.0, 80.0))
        bytes_sent = int(clamp(rng.normal(3500, 1800), 500, 500_000))
        bytes_received = int(clamp(rng.normal(14_000, 6000), 2_000, 800_000))
        session_idle_time = int(clamp(rng.normal(session_duration * 0.03, session_duration * 0.03), 0, 600))
    elif attack_type == "bot_activity":
        request_frequency = float(clamp(rng.normal(40.0, 10.0), 12.0, 120.0))
        bytes_sent = int(clamp(rng.normal(8_000, 4_500), 500, 1_500_000))
        bytes_received = int(clamp(rng.normal(18_000, 8_000), 1_500, 2_000_000))
        session_idle_time = int(clamp(rng.normal(session_duration * 0.01, session_duration * 0.02), 0, 300))
    elif attack_type == "privilege_escalation":
        request_frequency = float(clamp(rng.normal(profile.base_request_frequency + 3.0, 3.0), 2.0, 40.0))
        bytes_sent = int(clamp(rng.normal(profile.base_bytes_sent * 1.25, profile.base_bytes_sent * 0.35), 1_500, 9_000_000))
        bytes_received = int(clamp(rng.normal(profile.base_bytes_received * 1.30, profile.base_bytes_received * 0.40), 2_000, 15_000_000))
        session_idle_time = int(clamp(rng.normal(session_duration * 0.08, session_duration * 0.06), 5, 3600))
    elif attack_type == "phishing_session":
        request_frequency = float(clamp(rng.normal(profile.base_request_frequency * 0.92, 2.8), 1.0, 28.0))
        bytes_sent = int(clamp(rng.normal(profile.base_bytes_sent * 0.85, profile.base_bytes_sent * 0.32), 1_000, 6_000_000))
        bytes_received = int(clamp(rng.normal(profile.base_bytes_received * 0.95, profile.base_bytes_received * 0.35), 1_500, 8_000_000))
        session_idle_time = int(clamp(rng.normal(session_duration * 0.10, session_duration * 0.07), 10, 5400))
    else:  # insider_threat / malware_activity
        request_frequency = float(clamp(rng.normal(profile.base_request_frequency + 1.5, 4.0), 1.0, 45.0))
        if attack_type == "insider_threat":
            bytes_sent = int(clamp(rng.normal(profile.base_bytes_sent * 1.60, profile.base_bytes_sent * 0.45), 2_000, 20_000_000))
            bytes_received = int(clamp(rng.normal(profile.base_bytes_received * 1.05, profile.base_bytes_received * 0.30), 2_000, 12_000_000))
        else:
            bytes_sent = int(clamp(rng.normal(profile.base_bytes_sent * 0.70, profile.base_bytes_sent * 0.35), 1_000, 8_000_000))
            bytes_received = int(clamp(rng.normal(profile.base_bytes_received * 1.20, profile.base_bytes_received * 0.45), 2_000, 18_000_000))
        session_idle_time = int(clamp(rng.normal(session_duration * 0.06, session_duration * 0.05), 0, 3000))

    # Keep the relationship between rate and duration realistic.
    request_frequency = float(clamp(request_frequency * clamp(1.0 + rng.normal(0, 0.08), 0.85, 1.15), 1.0, 150.0))
    if duration_minutes < 1.0:
        duration_minutes = 1.0
    return request_frequency, bytes_sent, bytes_received, session_idle_time


def build_event_row(
    event_id: int,
    profile: UserProfile,
    timestamp: datetime,
    attack_type: str,
    last_geo: Tuple[float, float] | None,
    last_timestamp: datetime | None,
    rng: np.random.Generator,
) -> Tuple[Dict[str, object], Tuple[float, float]]:
    """Create a single telemetry record with correlated behavioral attributes."""

    login_hour = timestamp.hour
    day_of_week = timestamp.weekday()
    weekend = day_of_week >= 5
    vpn_used = sample_vpn_usage(profile, attack_type, rng)
    source_ip, known_malicious_ip, ip_reputation_score = sample_source_ip(profile, attack_type, vpn_used, rng)
    destination_ip = sample_destination_ip(attack_type, profile, rng)
    protocol_type = sample_protocol(attack_type, rng)
    encryption_used = sample_encryption(attack_type, vpn_used, rng)
    browser_type = sample_browser(attack_type, profile, rng)
    operating_system = sample_operating_system(attack_type, profile, rng)
    geo_city, geo_country, geo_lat, geo_lon, geo_distance, impossible_travel_detected = sample_geo_for_event(
        profile,
        attack_type,
        last_geo,
        last_timestamp,
        timestamp,
        rng,
    )

    login_attempts, failed_logins, failed_mfa_attempts, session_duration = sample_login_metrics(profile, attack_type, rng)
    request_frequency, bytes_sent, bytes_received, session_idle_time = sample_session_activity(
        profile,
        attack_type,
        session_duration,
        rng,
    )

    if attack_type == "normal":
        unusual_time_access = int((login_hour not in profile.usual_login_hours) or weekend)
    else:
        unusual_time_access = int((login_hour not in profile.usual_login_hours) or weekend or rng.random() < 0.35)

    # Attack-aware device trust. Insider threat can look trusted; external attacks usually do not.
    if attack_type == "normal":
        device_trust_score = float(clamp(rng.normal(profile.device_trust_score, 0.05), 0.20, 0.99))
    elif attack_type == "insider_threat":
        device_trust_score = float(clamp(rng.normal(max(profile.device_trust_score, 0.75), 0.08), 0.45, 0.99))
    elif attack_type == "privilege_escalation":
        device_trust_score = float(clamp(rng.normal(0.64, 0.12), 0.25, 0.94))
    elif attack_type in {"phishing_session", "malware_activity"}:
        device_trust_score = float(clamp(rng.normal(0.42, 0.15), 0.08, 0.86))
    else:
        device_trust_score = float(clamp(rng.normal(0.36, 0.14), 0.05, 0.78))

    average_user_session_duration = float(profile.base_session_duration)

    login_velocity = float(login_attempts / max(session_duration / 3600.0, 1 / 60))
    login_failure_ratio = float(failed_logins / max(login_attempts, 1))

    # Session packet size is a rough aggregation of observed traffic.
    packet_seed = (bytes_sent + bytes_received) / max(session_duration / 60.0, 1.0)
    network_packet_size = int(clamp(rng.normal(packet_seed / 18.0, 90.0), 48, 1500))

    risk_flags = [
        unusual_time_access,
        int(encryption_used == "None"),
        int(known_malicious_ip),
        int(impossible_travel_detected),
        int(device_trust_score < 0.55),
        int(failed_mfa_attempts > 0),
        int(login_failure_ratio > 0.30),
        int(browser_type in {"Unknown", "HeadlessChrome", "curl", "PowerShell"}),
    ]
    risk_factor_count = int(sum(risk_flags))

    risk_score = 0.0
    risk_score += 18 if unusual_time_access else 0
    risk_score += 22 if known_malicious_ip else 0
    risk_score += 12 if encryption_used == "None" else 0
    risk_score += 14 if impossible_travel_detected else 0
    risk_score += 10 if device_trust_score < 0.55 else 0
    risk_score += 8 if failed_mfa_attempts > 0 else 0
    risk_score += 8 if login_failure_ratio > 0.30 else 0
    risk_score += 6 if browser_type in {"Unknown", "HeadlessChrome", "curl", "PowerShell"} else 0
    risk_score += 4 if request_frequency > 25 else 0
    risk_score += 4 if attack_type != "normal" and profile.privilege_level >= 2 else 0
    risk_score = float(clamp(risk_score + rng.normal(0, 4), 0, 100))

    row = {
        "event_id": event_id,
        "timestamp": timestamp,
        "user_id": profile.user_id,
        "department": profile.department,
        "source_ip": source_ip,
        "destination_ip": destination_ip,
        "geo_location": f"{geo_city}, {geo_country}",
        "device_id": profile.device_id,
        "operating_system": operating_system,
        "vpn_used": int(vpn_used),
        "login_hour": login_hour,
        "day_of_week": day_of_week,
        "session_idle_time": session_idle_time,
        "request_frequency": round(request_frequency, 2),
        "bytes_sent": bytes_sent,
        "bytes_received": bytes_received,
        "account_age_days": profile.account_age_days,
        "privilege_level": profile.privilege_level,
        "privilege_level_label": PRIVILEGE_MAP[profile.privilege_level],
        "mfa_enabled": int(profile.mfa_enabled),
        "impossible_travel_detected": int(impossible_travel_detected),
        "device_trust_score": round(device_trust_score, 2),
        "failed_mfa_attempts": failed_mfa_attempts,
        "known_malicious_ip": int(known_malicious_ip),
        "attack_type": attack_type,
        "attack_detected": int(attack_type != "normal"),
        # Legacy + core behavioral fields
        "network_packet_size": network_packet_size,
        "protocol_type": protocol_type,
        "encryption_used": encryption_used,
        "login_attempts": login_attempts,
        "session_duration": int(round(session_duration)),
        "failed_logins": failed_logins,
        "unusual_time_access": unusual_time_access,
        "ip_reputation_score": ip_reputation_score,
        "browser_type": browser_type,
        # Derived / feature engineering fields
        "average_user_session_duration": int(round(average_user_session_duration)),
        "login_velocity": round(login_velocity, 2),
        "login_failure_ratio": round(login_failure_ratio, 3),
        "geo_distance_from_last_login": round(geo_distance, 2),
        "risk_factor_count": risk_factor_count,
        "risk_score": round(risk_score, 2),
    }

    return row, (geo_lat, geo_lon)


def generate_timestamp_sequence(
    profile: UserProfile,
    count: int,
    config: DatasetConfig,
    rng: np.random.Generator,
) -> List[datetime]:
    """Generate a sequence of timestamps with weekday/weekend and hour consistency."""

    if count <= 0:
        return []

    now = datetime.now()
    start = now - timedelta(days=config.days_back)
    day_weights = []
    calendar_days = [start + timedelta(days=i) for i in range(config.days_back + 1)]

    for day in calendar_days:
        day_weights.append(profile.weekend_bias if day.weekday() >= 5 else profile.weekday_bias)

    day_weights = np.array(day_weights, dtype=float)
    day_weights = day_weights / day_weights.sum()
    chosen_days = rng.choice(len(calendar_days), size=count, replace=True, p=day_weights)
    chosen_days.sort()

    timestamps: List[datetime] = []
    for day_index in chosen_days:
        day = calendar_days[int(day_index)]
        timestamps.append(day)

    return timestamps


def generate_dataset(config: DatasetConfig) -> pd.DataFrame:
    """Generate a full synthetic behavioral cybersecurity dataset."""

    _, rng, _ = set_seeds(config.seed)
    profiles = build_user_profiles(config, rng)

    user_weights = np.array(
        [
            1.2 + (0.6 if profile.privilege_level >= 1 else 0.0) + (0.3 if profile.is_targeted else 0.0)
            for profile in profiles
        ],
        dtype=float,
    )
    user_weights = user_weights / user_weights.sum()
    event_counts = rng.multinomial(config.rows, user_weights)

    records: List[Dict[str, object]] = []
    user_last_geo: Dict[str, Tuple[float, float]] = {}
    user_last_timestamp: Dict[str, datetime] = {}

    for profile, count in zip(profiles, event_counts):
        timestamps = generate_timestamp_sequence(profile, int(count), config, rng)
        for timestamp in sorted(timestamps):
            attack_type = sample_attack_type(profile, rng, config.attack_rate)
            row, current_geo = build_event_row(
                event_id=0,
                profile=profile,
                timestamp=timestamp,
                attack_type=attack_type,
                last_geo=user_last_geo.get(profile.user_id),
                last_timestamp=user_last_timestamp.get(profile.user_id),
                rng=rng,
            )
            user_last_geo[profile.user_id] = current_geo
            user_last_timestamp[profile.user_id] = timestamp
            records.append(row)

    df = pd.DataFrame(records)
    df = df.sort_values("timestamp").reset_index(drop=True)
    df["event_id"] = np.arange(1, len(df) + 1)

    # Keep event_id stable after sort.
    ordered_columns = ["event_id"] + [column for column in df.columns if column != "event_id"]
    df = df[ordered_columns]
    return df


def export_dataset(df: pd.DataFrame, config: DatasetConfig) -> List[Path]:
    """Export the dataset in the requested formats."""

    config.output_dir.mkdir(parents=True, exist_ok=True)
    exported_paths: List[Path] = []
    base_path = config.output_dir / config.output_name

    for fmt in config.export_formats:
        fmt_lower = fmt.lower().strip()
        if fmt_lower == "csv":
            path = base_path.with_suffix(".csv")
            df.to_csv(path, index=False)
            exported_paths.append(path)
        elif fmt_lower == "json":
            path = base_path.with_suffix(".json")
            df.to_json(path, orient="records", date_format="iso", indent=2)
            exported_paths.append(path)
        elif fmt_lower == "parquet":
            path = base_path.with_suffix(".parquet")
            try:
                df.to_parquet(path, index=False)
                exported_paths.append(path)
            except Exception as exc:  # pragma: no cover - graceful fallback
                print(f"Parquet export skipped: {exc}")
        else:
            print(f"Unknown export format skipped: {fmt}")

    return exported_paths


def probability_tuning_notes() -> List[str]:
    """Provide practical guidance for realism tuning and ML readiness."""

    return [
        "Keep normal traffic dominant: 80-88% normal, 12-20% attacks.",
        "Use high but not perfect MFA adoption: 80-95% for employees, higher for privileged users.",
        "Make malicious IP reputation scores cluster near 0.70-0.99 and normal IPs near 0.00-0.45.",
        "Keep brute force sessions short with many failed_logins and high login_velocity.",
        "Use insider threats with trusted devices, longer durations, and higher bytes_sent.",
        "Bias weekend and off-hours activity toward attacks, but keep some legitimate noise.",
        "Make impossible_travel_detected rare overall, but common for phishing and token theft scenarios.",
        "Allow a small amount of benign anomaly noise so the dataset is not trivially separable.",
    ]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate a synthetic behavioral cybersecurity dataset.")
    parser.add_argument("--rows", type=int, default=DEFAULT_ROWS, help="Number of rows to generate.")
    parser.add_argument("--seed", type=int, default=SEED, help="Random seed.")
    parser.add_argument("--days-back", type=int, default=DEFAULT_DAYS_BACK, help="Historical window in days.")
    parser.add_argument("--attack-rate", type=float, default=DEFAULT_ATTACK_RATE, help="Overall attack rate.")
    parser.add_argument("--num-users", type=int, default=None, help="Number of synthetic users to simulate.")
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(Path(__file__).resolve().parent),
        help="Directory for exported files.",
    )
    parser.add_argument(
        "--formats",
        type=str,
        default="csv,json,parquet",
        help="Comma-separated export formats.",
    )
    parser.add_argument(
        "--output-name",
        type=str,
        default=DEFAULT_OUTPUT_NAME,
        help="Base file name without extension.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = DatasetConfig(
        rows=args.rows,
        seed=args.seed,
        days_back=args.days_back,
        attack_rate=args.attack_rate,
        output_dir=Path(args.output_dir).expanduser().resolve(),
        output_name=args.output_name,
        num_users=args.num_users,
        export_formats=tuple(fmt.strip() for fmt in args.formats.split(",") if fmt.strip()),
    )

    df = generate_dataset(config)
    paths = export_dataset(df, config)

    print("Dataset generated successfully.")
    print(f"Rows: {len(df)}")
    print(f"Users: {df['user_id'].nunique()}")
    print(f"Attack rate: {df['attack_detected'].mean():.2%}")
    print(f"Attack types: {json.dumps(df['attack_type'].value_counts().to_dict(), indent=2)}")
    print("Exports:")
    for path in paths:
        print(f"- {path}")

    print("\nSample records:\n")
    print(df.head(8).to_string(index=False))

    print("\nProbability tuning notes:")
    for note in probability_tuning_notes():
        print(f"- {note}")


if __name__ == "__main__":
    main()
