#!/usr/bin/env python3
"""
Quick training script to populate the database with sample documents
and train the classifier.
"""

from database import save_document, fetch_documents, initialize_database
from classifier import train_model

# Sample training data with realistic document types
SAMPLE_DOCUMENTS = [
    {
        "title": "Invoice from Acme Corp",
        "content": "Invoice #2024-001 dated May 15, 2024. Bill to John Smith, 123 Business Ave. Items: Software License $5000, Support Contract $1200. Total Due: $6200. Payment terms: Net 30.",
        "label": "invoice",
    },
    {
        "title": "Monthly Sales Report",
        "content": "Sales Report for May 2024. Total revenue increased 15% from April. Key metrics: Unit sales 2,450, Average deal size $2,840. Regional breakdown: North 35%, South 28%, West 37%. Growth drivers: Enterprise segment and cloud migration.",
        "label": "report",
    },
    {
        "title": "Customer Service Agreement",
        "content": "This Service Agreement is entered into between Company A and Company B. Services include 24/7 support, response time 2 hours for critical issues, 8 hours for standard issues. Monthly fee $3,500. Term: 12 months with automatic renewal.",
        "label": "contract",
    },
    {
        "title": "Security Audit Findings",
        "content": "Security Audit Report Q2 2024. Vulnerabilities identified: 3 critical, 8 medium, 12 low. Critical issues include unpatched database, weak password policy, missing MFA. Remediation timeline: Critical by end of month, Medium within 60 days, Low within 90 days.",
        "label": "report",
    },
    {
        "title": "Invoice from TechVendor Inc",
        "content": "Invoice #INV-2024-5847. Vendor: TechVendor Inc. Date: May 10, 2024. Line items: Cloud hosting $2,000, Data transfer $450, Support add-on $300. Subtotal $2,750. Tax $220. Total $2,970. Due date June 10.",
        "label": "invoice",
    },
    {
        "title": "Non-Disclosure Agreement",
        "content": "Non-Disclosure Agreement executed between Company X and Company Y on May 1, 2024. Both parties agree to maintain confidentiality of proprietary information disclosed during business discussions. Confidentiality period: 3 years. Permitted disclosures: only to employees with need-to-know.",
        "label": "contract",
    },
    {
        "title": "Quarterly Performance Summary",
        "content": "Q1 2024 Performance Report. Employee: Jane Doe. Rating: Exceeds Expectations. Strengths: Leadership, communication, delivery. Areas for growth: Delegation, cross-team collaboration. Compensation increase: 6%. Promotion recommended for senior role.",
        "label": "report",
    },
    {
        "title": "Vendor Invoice #VEN-88821",
        "content": "Vendor invoice from Office Supplies Co. Invoice date May 20, 2024. Description: Office furniture, desk lamps, ergonomic chairs. Quantity: 12 units. Unit price: $180. Total amount: $2,160 before tax. Payment method: Net 45 terms.",
        "label": "invoice",
    },
]


def main():
    print("Initializing database...")
    initialize_database()
    
    print("Adding sample training documents...")
    for doc in SAMPLE_DOCUMENTS:
        saved = save_document(
            title=doc["title"],
            content=doc["content"],
            label=doc["label"],
            source="training",
        )
        print(f"  ✓ Added: {saved['title']} (label: {doc['label']})")
    
    print("\nFetching documents for training...")
    documents = fetch_documents()
    print(f"  Total documents in database: {len(documents)}")
    
    labeled_docs = [d for d in documents if str(d.get("label", "")).strip().lower() != "unlabeled"]
    print(f"  Labeled documents: {len(labeled_docs)}")
    
    if len(set(d["label"] for d in labeled_docs)) < 2:
        print("  ⚠ Not enough different labels to train. Adding more documents...")
        return False
    
    print("\nTraining classifier...")
    try:
        result = train_model(labeled_docs)
        print(f"  ✓ Training complete!")
        print(f"    - Labeled documents used: {result['sample_count']}")
        print(f"    - Number of classes: {result['label_count']}")
        print(f"    - Model saved to: {result['model_path']}")
        return True
    except Exception as e:
        print(f"  ✗ Training failed: {e}")
        return False


if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)
