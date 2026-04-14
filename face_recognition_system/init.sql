-- Create database if it doesn't exist
-- This will be executed when PostgreSQL container starts

-- Create extensions if needed
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";

-- Set default encoding
SET client_encoding = 'UTF8';

-- Set timezone
SET timezone = 'UTC';
