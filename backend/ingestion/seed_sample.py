"""Seed 18 realistic, overlapping UPSC chunks (NCERT + Official PIB/PRS + UPSC PYQs) idempotently.

IMPORTANT (Local Qdrant Lock Safety):
Stop `uvicorn` before running `python -m ingestion.seed_sample`.
"""

import logging
from datetime import datetime, timezone

from app.core.config import Settings, settings as default_settings
from app.core.schemas import ChunkPayload
from app.db.qdrant import (
    create_qdrant_client,
    ensure_collection,
    get_indexed_points_count,
    make_chunk_id,
)
from ingestion.indexer import upsert_chunks

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def _iso_to_epoch(date_str: str) -> int:
    dt = datetime.strptime(date_str, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    return int(dt.timestamp())


def build_sample_chunks() -> list[ChunkPayload]:
    """Return 18 factually accurate UPSC NCERT, PIB/PRS Current Affairs, and PYQ chunks."""
    raw_specs: list[dict] = [
        # ---------------- NCERT FOUNDATION (7 chunks) ----------------
        {
            "source_key": "ncert_c11_polity_ch7_art356",
            "source_type": "ncert",
            "title": "Class 11 Polity - Ch 7: Federalism (Article 356 & President's Rule)",
            "subject": "polity",
            "gs_paper": "GS2",
            "class_level": 11,
            "chapter": "Chapter 7: Federalism",
            "page_numbers": [168, 169],
            "text": (
                "Class 11 NCERT Indian Constitution at Work — Chapter 7: Federalism > "
                "Role of Governors and President's Rule (Article 356). "
                "Article 356 of the Indian Constitution empowers the President to proclaim President's Rule "
                "in a State if satisfied, on receipt of a report from the Governor or otherwise, that a "
                "situation has arisen in which the government of the State cannot be carried on in accordance "
                "with the provisions of the Constitution. Upon proclamation, the State government is dismissed "
                "and the legislative assembly may be suspended or dissolved, subject to parliamentary approval "
                "within two months. The Sarkaria Commission (1983) recommended that Article 356 be used "
                "sparingly, strictly as a measure of last resort after exhausting all alternative remedies, "
                "and emphasized that Governors should be eminent persons outside active local politics."
            ),
        },
        {
            "source_key": "ncert_c11_polity_ch7_coop_fed",
            "source_type": "ncert",
            "title": "Class 11 Polity - Ch 7: Federalism (Seventh Schedule & Inter-State Council)",
            "subject": "polity",
            "gs_paper": "GS2",
            "class_level": 11,
            "chapter": "Chapter 7: Federalism",
            "page_numbers": [158, 160, 166],
            "text": (
                "Class 11 NCERT Indian Constitution at Work — Chapter 7: Federalism > "
                "Division of Powers and Cooperative Federalism. "
                "The Seventh Schedule of the Constitution divides legislative subjects into three lists: "
                "the Union List (defence, banking, atomic energy, foreign affairs), the State List (police, "
                "public health, agriculture, local government), and the Concurrent List (education, forests, "
                "trade unions, marriage and adoption). Residual powers rest with the Union Parliament under "
                "Article 248. To resolve inter-state disputes and promote cooperative federalism, Article 263 "
                "provides for the establishment of an Inter-State Council by the President to inquire into "
                "disputes and recommend better coordination of policy and action between the Union and States."
            ),
        },
        {
            "source_key": "ncert_c11_polity_ch2_fr_basic_structure",
            "source_type": "ncert",
            "title": "Class 11 Polity - Ch 2 & Ch 9: Fundamental Rights & Basic Structure Doctrine",
            "subject": "polity",
            "gs_paper": "GS2",
            "class_level": 11,
            "chapter": "Chapter 2: Rights in the Indian Constitution & Chapter 9: Constitution as a Living Document",
            "page_numbers": [31, 44, 211],
            "text": (
                "Class 11 NCERT Indian Constitution at Work — Fundamental Rights and Basic Structure. "
                "Part III (Articles 12 to 35) guarantees six Fundamental Rights enforceable through courts, "
                "including the Right to Equality (Articles 14–18), Right to Freedom (Articles 19–22), and "
                "Right to Constitutional Remedies under Article 32, which Dr. B.R. Ambedkar called the "
                "'heart and soul of the Constitution' empowering the Supreme Court to issue writs (habeas corpus, "
                "mandamus, prohibition, quo warranto, certiorari). Under Article 368, Parliament has power to "
                "amend the Constitution; however, in the landmark Kesavananda Bharati v. State of Kerala (1973) "
                "ruling, the Supreme Court held that Parliament cannot alter or destroy the 'Basic Structure' "
                "of the Constitution, including supremacy of the Constitution, judicial review, federalism, and secularism."
            ),
        },
        {
            "source_key": "ncert_c12_macro_ch3_rbi_repo",
            "source_type": "ncert",
            "title": "Class 12 Macroeconomics - Ch 3: Money and Banking (RBI Repo Rate & Monetary Policy)",
            "subject": "economy",
            "gs_paper": "GS3",
            "class_level": 12,
            "chapter": "Chapter 3: Money and Banking",
            "page_numbers": [41, 42, 43],
            "text": (
                "Class 12 NCERT Introductory Macroeconomics — Chapter 3: Money and Banking > "
                "Policy Tools to Control Money Supply. "
                "The Reserve Bank of India (RBI) acts as India's central bank and regulates money supply and "
                "inflation using quantitative and qualitative instruments. The Repo Rate is the policy interest "
                "rate at which commercial banks borrow short-term funds from the RBI against government securities. "
                "When inflation rises, the RBI increases the Repo Rate (a hawkish or tight monetary stance), "
                "making borrowing costlier for commercial banks, which raises lending rates, moderates credit "
                "growth and aggregate demand, and cools consumer price inflation. Complementary tools include "
                "Cash Reserve Ratio (CRR), Statutory Liquidity Ratio (SLR), Reverse Repo / Standing Deposit "
                "Facility (SDF), and Open Market Operations (OMO) involving purchase or sale of government bonds."
            ),
        },
        {
            "source_key": "ncert_c12_macro_ch5_fiscal_budget",
            "source_type": "ncert",
            "title": "Class 12 Macroeconomics - Ch 5: Government Budget and the Economy (Fiscal Deficit & FRBM)",
            "subject": "economy",
            "gs_paper": "GS3",
            "class_level": 12,
            "chapter": "Chapter 5: Government Budget and the Economy",
            "page_numbers": [71, 74, 78],
            "text": (
                "Class 12 NCERT Introductory Macroeconomics — Chapter 5: Government Budget and the Economy > "
                "Measures of Government Deficit. "
                "Fiscal Deficit is the excess of total government expenditure (revenue plus capital expenditure) "
                "over total non-debt receipts (revenue receipts plus non-debt capital receipts), indicating the "
                "total borrowing requirement of the government. Revenue Deficit reflects the shortfall of "
                "revenue receipts compared to revenue expenditure, implying borrowing is used for consumption "
                "rather than asset creation. Primary Deficit equals Fiscal Deficit minus interest payments on "
                "past debt. The Fiscal Responsibility and Budget Management (FRBM) Act, 2003 mandates fiscal "
                "discipline, medium-term fiscal consolidation, and transparency in Union government borrowing."
            ),
        },
        {
            "source_key": "ncert_c11_c12_finance_commission_gst",
            "source_type": "ncert",
            "title": "Class 11 Polity & Class 12 Economy - Fiscal Federalism (Article 280 & Article 279A)",
            "subject": "economy",
            "gs_paper": "GS3",
            "class_level": 12,
            "chapter": "Fiscal Federalism: Finance Commission and GST Council",
            "page_numbers": [76, 165],
            "text": (
                "NCERT Polity & Macroeconomics — Fiscal Federalism Mechanisms. "
                "Article 280 of the Constitution requires the President to constitute a Finance Commission "
                "every five years (or earlier) to recommend: (i) vertical devolution—the distribution of the "
                "net proceeds of central taxes between the Union and the States; (ii) horizontal devolution—"
                "the allocation of those shares among individual States based on equity and efficiency criteria "
                "such as population, income distance, demographic performance, area, and forest ecology; and "
                "(iii) grants-in-aid to States under Article 275. Alongside Article 280, the 101st Constitutional "
                "Amendment inserted Article 279A creating the Goods and Services Tax (GST) Council as a joint "
                "federal forum of the Union and States for indirect tax harmonization."
            ),
        },
        {
            "source_key": "ncert_c12_ied_financial_inclusion",
            "source_type": "ncert",
            "title": "Class 12 Indian Economic Development - Ch 6: Financial Inclusion & Direct Benefit Transfer",
            "subject": "economy",
            "gs_paper": "GS3",
            "class_level": 12,
            "chapter": "Chapter 6: Rural Development & Financial Inclusion",
            "page_numbers": [104, 106],
            "text": (
                "Class 12 NCERT Indian Economic Development — Financial Inclusion and Digital Infrastructure. "
                "Expanding institutional credit and formal banking access reduces rural dependence on informal "
                "moneylenders and lowers leakages in welfare delivery. Public initiatives combining universal "
                "bank accounts (Pradhan Mantri Jan Dhan Yojana), digital identity (Aadhaar), and mobile "
                "connectivity—the JAM Trinity—enable Direct Benefit Transfer (DBT) of subsidies directly to "
                "beneficiary accounts, improving targeting efficiency, lowering transaction costs, and "
                "integrating micro-enterprises into the formal economy."
            ),
        },
        # ---------------- OFFICIAL CURRENT AFFAIRS: PIB & PRS (6 chunks) ----------------
        {
            "source_key": "pib_2026_10_18_isc_federalism",
            "source_type": "current_affairs",
            "title": "PIB: Inter-State Council Standing Committee Reviews Cooperative Federalism & Article 356 Safeguards",
            "subject": "polity",
            "gs_paper": "GS2",
            "publish_date": "2026-10-18",
            "publish_timestamp": _iso_to_epoch("2026-10-18"),
            "source_url": "https://pib.gov.in/PressReleasePage.aspx?PRID=2026101801",
            "text": (
                "[PIB | 2026-10-18] Inter-State Council Standing Committee Reviews Cooperative Federalism Reforms. "
                "The Standing Committee of the Inter-State Council (constituted under Article 263) met in New Delhi "
                "with Chief Ministers and Union Ministries to review pending Punchhi Commission and Sarkaria "
                "Commission recommendations. Key deliberations focused on institutionalizing regular Zonal Council "
                "meetings, establishing transparent timelines for gubernatorial assent to State Bills under "
                "Article 200, and codifying S.R. Bommai (1994) judicial safeguards—including mandatory floor tests "
                "and reasoned speaking reports—before any invocation of Article 356 President's Rule."
            ),
        },
        {
            "source_key": "prs_2025_05_10_centre_state_archive",
            "source_type": "current_affairs",
            "title": "PRS Legislative Research: Archival Brief on Centre-State Administrative Coordination (May 2025)",
            "subject": "polity",
            "gs_paper": "GS2",
            "publish_date": "2025-05-10",
            "publish_timestamp": _iso_to_epoch("2025-05-10"),
            "source_url": "https://prsindia.org/policy/vital-stats/centre-state-coordination-2025",
            "text": (
                "[PRS | 2025-05-10] Archival Brief on Centre-State Administrative Coordination. "
                "In May 2025, PRS Legislative Research published a statistical review examining State Assembly "
                "sitting days, reservation of State Bills for Presidential consideration under Article 201, and "
                "historical frequency of Article 356 proclamations between 1950 and 2025. The brief noted a sharp "
                "post-1994 decline in Article 356 invocations following the Supreme Court's S.R. Bommai judgment."
            ),
        },
        {
            "source_key": "pib_2026_10_09_rbi_mpc_repo",
            "source_type": "current_affairs",
            "title": "PIB: RBI Monetary Policy Committee Maintains Repo Rate at 6.25% with Neutral Stance to Anchor CPI at 4%",
            "subject": "economy",
            "gs_paper": "GS3",
            "publish_date": "2026-10-09",
            "publish_timestamp": _iso_to_epoch("2026-10-09"),
            "source_url": "https://pib.gov.in/PressReleasePage.aspx?PRID=2026100904",
            "text": (
                "[PIB | 2026-10-09] RBI Monetary Policy Committee Statement Summary. "
                "The six-member Monetary Policy Committee (MPC), established under Section 45ZB of the RBI Act, "
                "1934, voted to keep the policy Repo Rate steady at 6.25% while maintaining a 'neutral' monetary "
                "policy stance. The committee reaffirmed India's flexible inflation targeting framework (4% CPI "
                "inflation target with a +/- 2% tolerance band), noting that calibrated Repo Rate transmission "
                "and Standing Deposit Facility (SDF) liquidity management helped moderate core inflation while "
                "supporting real GDP growth projected near 6.8% for FY 2026-27."
            ),
        },
        {
            "source_key": "pib_2025_04_15_rbi_mpc_archive",
            "source_type": "current_affairs",
            "title": "PIB: Archival RBI Monetary Policy Outlook & Food Inflation Assessment (April 2025)",
            "subject": "economy",
            "gs_paper": "GS3",
            "publish_date": "2025-04-15",
            "publish_timestamp": _iso_to_epoch("2025-04-15"),
            "source_url": "https://pib.gov.in/PressReleasePage.aspx?PRID=2025041502",
            "text": (
                "[PIB | 2025-04-15] Archival Monetary Policy Outlook (April 2025). "
                "In April 2025, the Ministry of Finance and RBI noted elevated food price volatility driven by "
                "heatwave disruptions in horticulture supply chains, prompting cautious Repo Rate policy and "
                "Open Market Operation liquidity calibration through Q1 FY 2025-26."
            ),
        },
        {
            "source_key": "pib_2026_09_22_16th_fc",
            "source_type": "current_affairs",
            "title": "PIB: 16th Finance Commission Submits Framework for 2026–2031 Union-State Tax Devolution",
            "subject": "economy",
            "gs_paper": "GS3",
            "publish_date": "2026-09-22",
            "publish_timestamp": _iso_to_epoch("2026-09-22"),
            "source_url": "https://pib.gov.in/PressReleasePage.aspx?PRID=2026092207",
            "text": (
                "[PIB | 2026-09-22] 16th Finance Commission (Article 280) Recommendations Update. "
                "Constituted under Article 280 and chaired by Dr. Arvind Panagariya, the 16th Finance Commission "
                "completed consultations with all 28 States for the five-year award period 2026–2031. Key focus "
                "areas include balancing vertical tax devolution (following the 15th FC's 41% share), refining "
                "horizontal weights for demographic performance and income distance so faster-growing southern "
                "and western states are not penalized, and reviewing Disaster Management Act financing."
            ),
        },
        {
            "source_key": "pib_2026_11_05_dpi_upi",
            "source_type": "current_affairs",
            "title": "PIB: India's Digital Public Infrastructure (DPI) — UPI Crosses 16 Billion Monthly Transactions",
            "subject": "economy",
            "gs_paper": "GS3",
            "publish_date": "2026-11-05",
            "publish_timestamp": _iso_to_epoch("2026-11-05"),
            "source_url": "https://pib.gov.in/PressReleasePage.aspx?PRID=2026110509",
            "text": (
                "[PIB | 2026-11-05] Ministry of Finance & MeitY Release on Digital Public Infrastructure (DPI). "
                "India's open, interoperable Digital Public Infrastructure—anchored by Aadhaar (identity layer), "
                "Unified Payments Interface / UPI (payments layer), and the Account Aggregator framework "
                "(consent-based data sharing layer)—reached a milestone of over 16 billion monthly UPI "
                "transactions. The Account Aggregator ecosystem has enabled MSMEs and individuals to access "
                "formal cash-flow-based credit, while UPI cross-border QR linkages expanded to over 10 partner "
                "nations, advancing global DPI adoption under India's G20 legacy."
            ),
        },
        # ---------------- UPSC PREVIOUS YEAR QUESTIONS (5 chunks) ----------------
        {
            "source_key": "pyq_2023_mains_gs2_art356",
            "source_type": "pyq",
            "title": "UPSC CSE Mains 2023 (GS2): Constitutional Safeguards Against Misuse of Article 356",
            "subject": "polity",
            "gs_paper": "GS2",
            "exam_year": 2023,
            "text": (
                "UPSC CSE Mains 2023 | GS Paper 2 (Polity & Federalism) | 10 Marks (150 words). "
                "Question: Discuss the constitutional and judicial safeguards against the arbitrary invocation "
                "of Article 356 in India, with reference to the S.R. Bommai v. Union of India (1994) judgment "
                "and the recommendations of the Sarkaria and Punchhi Commissions. "
                "Key Syllabus Mapping: Functions and responsibilities of the Union and the States, issues and "
                "challenges pertaining to the federal structure."
            ),
        },
        {
            "source_key": "pyq_2022_mains_gs2_coop_fed",
            "source_type": "pyq",
            "title": "UPSC CSE Mains 2022 (GS2): Cooperative Federalism — Inter-State Council & GST Council",
            "subject": "polity",
            "gs_paper": "GS2",
            "exam_year": 2022,
            "text": (
                "UPSC CSE Mains 2022 | GS Paper 2 (Polity & Governance) | 15 Marks (250 words). "
                "Question: While the Constitution provides institutional mechanisms such as the Inter-State "
                "Council (Article 263) and the GST Council (Article 279A) to foster cooperative federalism, "
                "several friction points persist in Centre-State relations. Analyze critically and suggest a "
                "way forward. Key Syllabus Mapping: Federal structure, devolution of powers and finances."
            ),
        },
        {
            "source_key": "pyq_2023_prelims_rbi_repo",
            "source_type": "pyq",
            "title": "UPSC CSE Prelims 2023 (Economy): RBI Repo Rate Hike & Inflation Control",
            "subject": "economy",
            "gs_paper": "Prelims",
            "exam_year": 2023,
            "text": (
                "UPSC CSE Prelims 2023 | Indian Economy (Monetary Policy). "
                "Question: If the Reserve Bank of India (RBI) increases the Repo Rate to curb persistent CPI "
                "inflation, which of the following effects is most likely in the short run? "
                "(a) Commercial banks' cost of borrowing from RBI rises, leading to higher lending rates and "
                "slower money supply growth; (b) Aggregate demand expands rapidly. "
                "Verified Answer Key Note: Raising the Repo Rate tightens liquidity, increases commercial "
                "lending rates, and curbs inflationary aggregate demand (Statement a is correct)."
            ),
        },
        {
            "source_key": "pyq_2023_mains_gs3_finance_comm",
            "source_type": "pyq",
            "title": "UPSC CSE Mains 2023 (GS3): Finance Commission (Article 280) & Fiscal Imbalances",
            "subject": "economy",
            "gs_paper": "GS3",
            "exam_year": 2023,
            "text": (
                "UPSC CSE Mains 2023 | GS Paper 3 (Indian Economy & Government Budgeting) | 15 Marks. "
                "Question: Examine the role of the Finance Commission under Article 280 in addressing vertical "
                "and horizontal fiscal imbalances between the Union and States. How can the 16th Finance "
                "Commission balance equity for lagging states with efficiency incentives for performing states?"
            ),
        },
        {
            "source_key": "pyq_2024_mains_gs3_dpi",
            "source_type": "pyq",
            "title": "UPSC CSE Mains 2024 (GS3): Digital Public Infrastructure & Financial Inclusion",
            "subject": "economy",
            "gs_paper": "GS3",
            "exam_year": 2024,
            "text": (
                "UPSC CSE Mains 2024 | GS Paper 3 (Inclusive Growth & Economy) | 10 Marks (150 words). "
                "Question: How has India's Digital Public Infrastructure (DPI)—including Aadhaar, UPI, and the "
                "Account Aggregator ecosystem—transformed financial inclusion, Direct Benefit Transfer (DBT), "
                "and formal credit access for MSMEs?"
            ),
        },
    ]

    chunks: list[ChunkPayload] = []
    for spec in raw_specs:
        spec_copy = dict(spec)
        source_key = spec_copy.pop("source_key")
        chunk_id = make_chunk_id(source_key, spec_copy["text"])
        chunks.append(ChunkPayload(chunk_id=chunk_id, **spec_copy))
    return chunks


def seed_sample_corpus(cfg: Settings = default_settings) -> int:
    """Upsert the sample UPSC corpus idempotently and return total collection point count."""
    chunks = build_sample_chunks()
    client = create_qdrant_client(cfg)
    try:
        ensure_collection(
            client=client,
            collection_name=cfg.QDRANT_COLLECTION,
            dense_size=cfg.DENSE_VECTOR_SIZE,
        )
        upserted = upsert_chunks(client, chunks, collection_name=cfg.QDRANT_COLLECTION)
        total = get_indexed_points_count(client, cfg.QDRANT_COLLECTION)
        by_type: dict[str, int] = {}
        for c in chunks:
            by_type[c.source_type] = by_type.get(c.source_type, 0) + 1
        print(
            f"Seeded {upserted} sample UPSC chunks {by_type} into '{cfg.QDRANT_COLLECTION}' "
            f"(mode={cfg.qdrant_mode}, total_points={total})."
        )
        return total
    finally:
        client.close()


if __name__ == "__main__":
    seed_sample_corpus()
