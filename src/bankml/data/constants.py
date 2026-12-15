"""The data contract in one place: column names, allowed values and constants."""

from enum import StrEnum
from typing import Final


class Job(StrEnum):
    ADMIN = "admin"
    BLUE_COLLAR = "blue_collar"
    ENTREPRENEUR = "entrepreneur"
    HOUSEMAID = "housemaid"
    MANAGEMENT = "management"
    RETIRED = "retired"
    SELF_EMPLOYED = "self_employed"
    SERVICES = "services"
    STUDENT = "student"
    TECHNICIAN = "technician"
    UNEMPLOYED = "unemployed"


class MaritalStatus(StrEnum):
    DIVORCED = "divorced"  # includes widowed, per the dataset documentation
    MARRIED = "married"
    SINGLE = "single"


class Education(StrEnum):
    PRIMARY = "primary"
    SECONDARY = "secondary"
    TERTIARY = "tertiary"


class ContactChannel(StrEnum):
    CELLULAR = "cellular"
    TELEPHONE = "telephone"


class PreviousOutcome(StrEnum):
    FAILURE = "failure"
    OTHER = "other"
    SUCCESS = "success"


# Raw CSV column -> clean column. The order here is the order of the raw file.
RAW_TO_CLEAN: Final[dict[str, str]] = {
    "age": "age",
    "job": "job",
    "marital": "marital_status",
    "education": "education",
    "default": "has_credit_default",
    "balance": "balance",
    "housing": "has_housing_loan",
    "loan": "has_personal_loan",
    "contact": "contact_channel",
    "day": "contact_day",
    "month": "contact_month",
    "duration": "call_duration_s",
    "campaign": "campaign_contacts",
    "pdays": "days_since_prev_campaign",
    "previous": "previous_contacts",
    "poutcome": "previous_outcome",
    "y": "subscribed",
}

RAW_TEXT_COLUMNS: Final = (
    "job",
    "marital",
    "education",
    "default",
    "housing",
    "loan",
    "contact",
    "month",
    "poutcome",
    "y",
)
RAW_INT_COLUMNS: Final = ("age", "balance", "day", "duration", "campaign", "pdays", "previous")

# Final column order of the cleaned dataset.
CLEAN_COLUMNS: Final = (
    "source_row",
    "age",
    "job",
    "marital_status",
    "education",
    "has_credit_default",
    "balance",
    "has_housing_loan",
    "has_personal_loan",
    "contact_channel",
    "contact_day",
    "contact_month",
    "call_duration_s",
    "campaign_contacts",
    "previously_contacted",
    "days_since_prev_campaign",
    "previous_contacts",
    "previous_outcome",
    "subscribed",
)

TARGET: Final = "subscribed"
ROW_ID: Final = "source_row"  # position in the original file; the file is ordered by date

# Known only AFTER the call ends, so it cannot be used to decide whom to call.
LEAKY_COLUMNS: Final = ("call_duration_s",)

CATEGORICAL_ENUMS: Final[dict[str, type[StrEnum]]] = {
    "job": Job,
    "marital_status": MaritalStatus,
    "education": Education,
    "contact_channel": ContactChannel,
    "previous_outcome": PreviousOutcome,
}

MISSING_TOKEN: Final = "unknown"  # noqa: S105  (not a password)
YES_NO: Final = {"yes": True, "no": False}
NEVER_CONTACTED: Final = -1  # sentinel used in the raw `pdays` column

MONTHS: Final[dict[str, int]] = {
    "jan": 1,
    "feb": 2,
    "mar": 3,
    "apr": 4,
    "may": 5,
    "jun": 6,
    "jul": 7,
    "aug": 8,
    "sep": 9,
    "oct": 10,
    "nov": 11,
    "dec": 12,
}
# February is 29 because the data spans 2008-2010 and we do not know the year of each row.
MAX_DAY_IN_MONTH: Final[dict[int, int]] = {
    1: 31,
    2: 29,
    3: 31,
    4: 30,
    5: 31,
    6: 30,
    7: 31,
    8: 31,
    9: 30,
    10: 31,
    11: 30,
    12: 31,
}
