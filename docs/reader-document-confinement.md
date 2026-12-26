# Catalog-scoped processed text reads

This narrow, source-only reader correction covers MCP `get_document_text`,
`get_document_chunks`, and authenticated HTTP `GET /documents/{doc_id}/text`.
The existing reader bearer authorizes its configured catalog, **not an
arbitrary filesystem path**. It is not a tenant or per-record ACL. Do not use
this change as evidence of shared-tenant isolation.

The external text/chunk handlers require an exact canonical lowercase UUID
and one matching published index row with matching document metadata/content
hash. No metadata-supplied path is opened. Every configured root ancestor (normal relative roots resolved from the process's
actual cwd, no parent components), catalog file, processed directory, document
directory and fixed artifact files are opened
using Linux directory-relative file descriptors and no-follow semantics;
nonregular or multiply-linked files, any symlink, unknown/uncatalogued IDs,
duplicate JSON keys, nonfinite JSON values, duplicate/malformed records,
identity/digest mismatch and unavailable files fail closed. Only the trusted configured root path is accepted; no caller controls it.
A publication scheme relying on symlink aliases or hardlinked files requires a
separate verified policy; none is assumed here. The anchored
reader is valid only inside its context and the chunk geo fallback uses that
same reader rather than opening an unconfined path. The current catalog and
volume remain trusted deployment inputs, not an authorization database.

Successful text and chunk results keep their existing raw string/JSON array
shape, including geo/page-source enrichment. HTTP text success retains its
JSON fields. Denials are uniform fixed not-found messages (HTTP 404) without
echoing caller IDs, file paths or system errors. The existing bounded
full-text read gate remains unchanged. No write operation or role is added.
Internal storage methods remain unchanged for ingestion and other workflows;
this is not a review or security claim for every document/image/metadata API,
search fallback, catalog writer, or publish/release procedure.

Offline tests use temporary synthetic catalog/artifact data only. Run
`python3 -B -m unittest discover -s tests -p test_catalog_document_confinement.py -v`.
The full authenticated MCP/HTTP test and adjusted read-gate health test
require the normal project test dependencies, with the existing isolated
test fixtures. No production RAG volume, model/provider, live route, or
deployment is created or accessed by this source change.
