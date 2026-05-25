-- Storage schema for Pulvan Auditar decisions.
CREATE TABLE IF NOT EXISTS credit_decision (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    applicant_name TEXT NOT NULL,
    income REAL NOT NULL,
    credit_score INTEGER NOT NULL,
    age INTEGER NOT NULL,
    existing_debt REAL NOT NULL,
    approved INTEGER NOT NULL,
    probability REAL NOT NULL,
    explanation TEXT,
    decision_date TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
