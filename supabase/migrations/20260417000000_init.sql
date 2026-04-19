-- Portfolio schema: synthetic claims / encounters + pgvector
create extension if not exists "pgcrypto";
create extension if not exists "vector";

create table if not exists embedding_meta (
  id text primary key default 'default',
  model_name text not null,
  embedding_dim int not null,
  updated_at timestamptz not null default now()
);

create table if not exists patients (
  id uuid primary key default gen_random_uuid(),
  member_id text not null unique,
  full_name text not null,
  birth_date date not null
);

create table if not exists encounters (
  id uuid primary key default gen_random_uuid(),
  patient_id uuid not null references patients (id) on delete cascade,
  started_at timestamptz not null,
  chief_complaint text not null,
  facility text not null
);

create table if not exists claims (
  id uuid primary key default gen_random_uuid(),
  patient_id uuid not null references patients (id) on delete cascade,
  encounter_id uuid references encounters (id) on delete set null,
  payer text not null,
  status text not null,
  service_date date not null,
  amount_cents int not null,
  cpt_codes text[] not null default '{}',
  icd_codes text[] not null default '{}',
  denial_reason text,
  payer_notes text,
  document_text text not null,
  content_hash text,
  embedding vector (384)
);

create index if not exists idx_claims_patient on claims (patient_id);
create index if not exists idx_claims_service_date on claims (service_date);
create index if not exists idx_claims_payer on claims (payer);
create index if not exists idx_claims_status on claims (status);

-- ANN index (safe for empty/small tables; tune for very large N on Supabase docs)
create index if not exists idx_claims_embedding_hnsw on claims using hnsw (embedding vector_cosine_ops)
where
  embedding is not null;

create or replace function match_claims (
  query_embedding vector (384),
  match_count int default 20,
  payer_filter text default null,
  status_filter text default null,
  service_after date default null,
  service_before date default null,
  denied_only boolean default false
) returns table (
  claim_id uuid,
  distance float
)
language sql
stable
as $$
  select
    c.id,
    (c.embedding <=> query_embedding)::float as distance
  from claims c
  where
    c.embedding is not null
    and (
      payer_filter is null
      or lower(c.payer) = lower(payer_filter)
    )
    and (
      status_filter is null
      or lower(c.status) = lower(status_filter)
    )
    and (service_after is null or c.service_date >= service_after)
    and (service_before is null or c.service_date <= service_before)
    and (
      not denied_only
      or lower(c.status) = 'denied'
    )
  order by c.embedding <=> query_embedding
  limit greatest(match_count, 1);
$$;
