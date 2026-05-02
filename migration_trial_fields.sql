-- Migration: Trial Daily Limit + Win-Back Felder
-- Ausführen in Supabase → SQL Editor

ALTER TABLE profiles
  ADD COLUMN IF NOT EXISTS trial_msg_count  INTEGER DEFAULT 0,
  ADD COLUMN IF NOT EXISTS trial_msg_date   DATE,
  ADD COLUMN IF NOT EXISTS winback_status   TEXT DEFAULT NULL,
  ADD COLUMN IF NOT EXISTS winback_feedback TEXT DEFAULT NULL,
  ADD COLUMN IF NOT EXISTS canceled_at      TIMESTAMPTZ DEFAULT NULL;
