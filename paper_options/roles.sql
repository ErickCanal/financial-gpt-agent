-- Example roles for the options paper-trading store. Run once as a superuser, then run
-- `python -m paper_options init-db` with PAPER_POSTGRES_ADMIN_DSN pointing at paper_admin.
-- Change the passwords. docker-compose.yml runs this file on first start.
--
--   paper_admin  owns the tables; BYPASSRLS, used only for init-db and the rebuild.
--   paper_app    the Streamlit app and the consumers; row-level security applies to it.

CREATE ROLE paper_admin LOGIN PASSWORD 'paper_admin' BYPASSRLS;
CREATE ROLE paper_app   LOGIN PASSWORD 'paper_app';
CREATE DATABASE paper OWNER paper_admin;
\connect paper
GRANT USAGE ON SCHEMA public TO paper_app;
ALTER DEFAULT PRIVILEGES FOR ROLE paper_admin IN SCHEMA public
    GRANT SELECT, INSERT, UPDATE, DELETE ON TABLES TO paper_app;
ALTER DEFAULT PRIVILEGES FOR ROLE paper_admin IN SCHEMA public
    GRANT USAGE ON SEQUENCES TO paper_app;
