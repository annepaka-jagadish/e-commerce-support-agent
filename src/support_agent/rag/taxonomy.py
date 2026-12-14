from enum import StrEnum


class Layer(StrEnum):
    L1_HOUSE_HELP = "l1_house_help"
    L2_LAW = "l2_law"
    L3_LOGISTICS = "l3_logistics"
    L4_PAYMENTS = "l4_payments"
    L5_GRIEVANCE = "l5_grievance"
    L6_DISTRACTOR = "l6_distractor"
    L7_JUDGMENT = "l7_judgment"


class DocType(StrEnum):
    help_page = "help_page"
    faq = "faq"
    policy = "policy"
    statute = "statute"
    regulation = "regulation"
    circular = "circular"
    press_release = "press_release"
    judgment = "judgment"
    distractor_page = "distractor_page"


class AuthorityLevel(StrEnum):
    tool_result = "tool_result"
    house_policy = "house_policy"
    law_regulation = "law_regulation"
    faq_reference = "faq_reference"
    retailer_reference = "retailer_reference"
    legal_context_only = "legal_context_only"


AUTHORITY_RANK: dict[AuthorityLevel, int] = {
    AuthorityLevel.tool_result: 5,
    AuthorityLevel.house_policy: 4,
    AuthorityLevel.law_regulation: 3,
    AuthorityLevel.faq_reference: 2,
    AuthorityLevel.retailer_reference: 1,
    AuthorityLevel.legal_context_only: 0,
}


class Topic(StrEnum):
    orders = "orders"
    shipping = "shipping"
    returns = "returns"
    refunds = "refunds"
    cancellation = "cancellation"
    addresses = "addresses"
    payments = "payments"
    account = "account"
    legal = "legal"
    general = "general"


class WindowSource(StrEnum):
    tool_db = "tool_db"
    retailer_reference = "retailer_reference"
    law = "law"
    none = "none"


class Language(StrEnum):
    en = "en"
    hi = "hi"
    hinglish = "hinglish"
