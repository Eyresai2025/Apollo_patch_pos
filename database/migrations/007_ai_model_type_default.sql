-- Reconcile the AI model type default across historical installations.
-- Preserve all existing AI model records.

ALTER TABLE {{schema}}.ai_models
    ALTER COLUMN model_type SET DEFAULT 'UNSPECIFIED';