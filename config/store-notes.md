# Store notes

Syntax features of each data store version that its introspection queries cannot list
(clauses, operators, query options). One section per store and version; each line names the
feature and the document it was checked in. Kept by hand; the inventory copies this file.

## <store> <version>

## neo4j 2026.09.0 (community)
- Vector index additional properties for filtered search: `CREATE VECTOR INDEX ... FOR (n:Label) ON n.embedding WITH [n.prop1, n.prop2] OPTIONS {...}` (introduced 2026.01); a vector search can then filter on those properties inside the index. Checked in: https://neo4j.com/docs/cypher-manual/current/indexes/semantic-indexes/vector-indexes/
- Vector index config options: `vector.dimensions`, `vector.similarity_function`, `vector.quantization.type`, `vector.hnsw.m`; an index is usable only when its state is ONLINE; `SHOW VECTOR INDEXES YIELD *` shows options, state and createStatement. Checked in: the same page.
