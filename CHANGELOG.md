# Changelog

## Unreleased

### Features

- **decision models**: opt-in typed decision providers for agent routing, skill selection, tool
  shortlisting, and RAG gating. YAML `decision_models:` + `decisions:` blocks, state-and-questions
  and OpenAI-compatible dialects over a bounded `httpx` transport, an LLM-backed fallback, a
  deterministic stub, confidence thresholds, and LLM fallback on any failure. See ADR-001..006 in
  the decision-layer iteration.

# CHANGELOG

<!-- version list -->

## v1.15.0 (2026-12-15)

### Bug Fixes

- **mcp**: Clear inherited environment for stdio child processes
  ([`1c53d57`](https://github.com/gadz82/orchid/commit/1c53d5739d3f33d5215776d83f1bb06a3d05deab))

- **mcp**: Cover stdio lifecycle and tighten transport schema
  ([`bca4e67`](https://github.com/gadz82/orchid/commit/bca4e67d4539b89fb87f6373ee97f7c5173d14dd))

- **mcp**: Refuse bare stdio executables without a declared PATH
  ([`4d87206`](https://github.com/gadz82/orchid/commit/4d87206a6e88c67550f1a5711bd8b1f8be8b1638))

- **mcp**: Reject relative stdio executable paths
  ([`502415c`](https://github.com/gadz82/orchid/commit/502415c87f483481cf97a661bb886990289741ba))

- **mcp**: Validate env names and honor declared PATH
  ([`0682bea`](https://github.com/gadz82/orchid/commit/0682bea3896d144c423d38c13e87a1d4af686762))

### Documentation

- **context**: Record orchid-coding v1 loading, MCP router and facade guidance
  ([`84d34fa`](https://github.com/gadz82/orchid/commit/84d34fa302ca1bca688fde06122b71fa5cc014b6))

### Features

- **mcp**: Add the declared stdio transport
  ([`022903d`](https://github.com/gadz82/orchid/commit/022903d04516e3c909fbec8f03a3f483c6418485))

### Testing

- **mcp**: Cover command validation and mcp 1.x server compatibility
  ([`1f989aa`](https://github.com/gadz82/orchid/commit/1f989aaa3c13d731049200bd16047ed915da4e5e))


## v1.14.0 (2026-12-14)

### Bug Fixes

- **events**: Ignore LangChain-generated message ids
  ([`fe2d68a`](https://github.com/gadz82/orchid/commit/fe2d68a07516402359f442e7763a64baf65b6ee7))

- **events**: Order extra runner checks and cover coding boot
  ([`9d4d930`](https://github.com/gadz82/orchid/commit/9d4d930c84e7e853ec518acd2445934dbeeadf91))

- **events**: Validate extra job runner targets before boot
  ([`5bdab1d`](https://github.com/gadz82/orchid/commit/5bdab1d8d09a1abfa0365d18dd3d22eae9d8bfa4))

### Documentation

- Document the coding target seams
  ([`29a997d`](https://github.com/gadz82/orchid/commit/29a997de4c3859bd59ceeb38cd2e30b20c89481a))

- Document the data pipeline feature
  ([`50c662f`](https://github.com/gadz82/orchid/commit/50c662fd432dd027023fa7d0f285029307544d07))

- **code**: Anchor the coding trigger schema
  ([`90bd7f4`](https://github.com/gadz82/orchid/commit/90bd7f4992fc0782ce3e0f9b5a827a79336072ee))

### Features

- **config**: Expose env interpolation for layered loaders
  ([`e63e730`](https://github.com/gadz82/orchid/commit/e63e73081ea653390154079025e6cfac8c61e8ff))

- **events**: Add coding emit targets to triggers
  ([`4960318`](https://github.com/gadz82/orchid/commit/4960318c714f5bd4964f3b2606cb3dfb05c52470))

- **events**: Add coding job target and extra job runners
  ([`84ab8bf`](https://github.com/gadz82/orchid/commit/84ab8bf89380a2fb45e7794ed7bc9516d9a8f3e5))

- **events**: Keep the submitted run id in coding input
  ([`22af29d`](https://github.com/gadz82/orchid/commit/22af29d797dc01d816a5f40207910e0fd29d0298))

### Testing

- **mcp**: Pin v0 transport seam contract
  ([`4b2d75f`](https://github.com/gadz82/orchid/commit/4b2d75f7b9f94d680381f2e1e34a1a2e3c0f7e99))


## v1.13.0 (2026-11-20)

### Bug Fixes

- Satisfy ruff SIM102 in the pipeline config validator
  ([`afb9a34`](https://github.com/gadz82/orchid/commit/afb9a34627f1d7e16578599be8ba8ca58c40f8e8))

### Features

- Add typed data pipelines as a run-scoped DAG execution model
  ([`ab5e6d1`](https://github.com/gadz82/orchid/commit/ab5e6d1f75acb90008203eca4c6beed64cb1247a))


## v1.12.1 (2026-11-16)

### Bug Fixes

- **checkpointing**: Load entry-point plugins on direct factory use
  ([`494a930`](https://github.com/gadz82/orchid/commit/494a93038efca70afa919632d69d7fefcb235229))


## v1.12.0 (2026-11-16)

### Bug Fixes

- **decision**: Bound the call, verify peers, harden parsing (P-003)
  ([`7c32ff1`](https://github.com/gadz82/orchid/commit/7c32ff183ce7ff4aa82086909cfe533aa40af122))

- **decision**: Close config bypasses after CR (P-002)
  ([`b372d4e`](https://github.com/gadz82/orchid/commit/b372d4e6bc070a16bd919719b2229f817c110c15))

- **decision**: Close factory and LLM review findings (P-006)
  ([`46a7418`](https://github.com/gadz82/orchid/commit/46a74187fb4b61cc0a29541ba680a9f096d40bbb))

- **decision**: Complete routing metadata, fallback, and projection (P-008)
  ([`c63c04a`](https://github.com/gadz82/orchid/commit/c63c04ac92ac8b37ca39982e95c8352a1b74643e))

- **decision**: Harden contract validation after CR (P-001)
  ([`730a143`](https://github.com/gadz82/orchid/commit/730a143d007e9b928126bc92165b417122264bf4))

- **decision**: Make reload transactional and build only referenced providers (P-007)
  ([`7c785b9`](https://github.com/gadz82/orchid/commit/7c785b9f40ee885ce02753e057dcb8dbfcb409eb))

- **decision**: Strict answer validation in state-and-questions adapter (P-004)
  ([`c4d32f5`](https://github.com/gadz82/orchid/commit/c4d32f5c8a89a85b184d137714c10c880068d55c))

- **decision**: Strict positional matching and presence-aware validation (P-005)
  ([`ddfba24`](https://github.com/gadz82/orchid/commit/ddfba24caba7f2b766032f9a2fa1cc0b7b824c15))

### Chores

- **orchid-sdd**: Migrate workspace knowledge and memory [skip ci]
  ([`6fe73cb`](https://github.com/gadz82/orchid/commit/6fe73cb868fbb09c8597966b94ff7f72b3422c34))

### Documentation

- **decision**: Anchor the RAG explorer port
  ([`bcba2f0`](https://github.com/gadz82/orchid/commit/bcba2f04b4b490e46267948fd48218b69c4a5e05))

### Features

- **decision**: Add bounded HTTP transport with egress and breaker (P-003)
  ([`3167c19`](https://github.com/gadz82/orchid/commit/3167c1931dc0fcfc65fc349f817acbb8e9c91cb9))

- **decision**: Add decision configuration schema and resolution (P-002)
  ([`db733d1`](https://github.com/gadz82/orchid/commit/db733d1318a1f8d951873da1ca390627f8d021c3))

- **decision**: Add decision-backed model routing (P-003)
  ([`ca1b886`](https://github.com/gadz82/orchid/commit/ca1b886e47e594d067f6360ff25fbc3cc49093f4))

- **decision**: Add decision-first agent skill detection (P-009)
  ([`1775f6f`](https://github.com/gadz82/orchid/commit/1775f6fb0ecd670c289715e303a6c8372a4b259d))

- **decision**: Add decision-first supervisor routing (P-008)
  ([`abae19b`](https://github.com/gadz82/orchid/commit/abae19bb817288b7a54cfae8321e9058602fbb71))

- **decision**: Add LLM, stub, factory, and protocol registry (P-006)
  ([`c902455`](https://github.com/gadz82/orchid/commit/c902455ac3b152f85f399c7d60e2cfb7f5c316a7))

- **decision**: Add OpenAI-compatible adapter and contract suite (P-005)
  ([`96ae9c4`](https://github.com/gadz82/orchid/commit/96ae9c45dc82b1ab6caa390a8cce94533aba0e8a))

- **decision**: Add pluggable decision-point registry (P-001)
  ([`33c485e`](https://github.com/gadz82/orchid/commit/33c485e083e21016eda50f066218cf40cbdc1ca1))

- **decision**: Add provider-agnostic decision contract (P-001)
  ([`3b43548`](https://github.com/gadz82/orchid/commit/3b43548320889efade7ec6bad8c2d805dc844c3f))

- **decision**: Add self.decide helper, skill metadata, and default fallback
  ([`6f7a2f8`](https://github.com/gadz82/orchid/commit/6f7a2f837597d827621b8093758d1c9c29045d44))

- **decision**: Add state-and-questions adapter (P-004)
  ([`4d81e8e`](https://github.com/gadz82/orchid/commit/4d81e8e6a99e1beea1c0ef6be1f25291f207e109))

- **decision**: Add stub config, skill hardening, and decision docs (P-009, P-012)
  ([`d07ede6`](https://github.com/gadz82/orchid/commit/d07ede63f5328d63507adb7f3c28fbca5eb9e43a))

- **decision**: Add tool choice and agentic loop decisions (P-004)
  ([`8035556`](https://github.com/gadz82/orchid/commit/8035556d81a05ffed67b8bd193d9404ae655b394))

- **decision**: Add tool shortlist and RAG gating (P-010, P-011)
  ([`6ed2a18`](https://github.com/gadz82/orchid/commit/6ed2a18cbb558a7816d5b1973bb41dcc1eb660bf))

- **decision**: Allow a per-provider decide_path for Jev-style endpoints
  ([`34cb250`](https://github.com/gadz82/orchid/commit/34cb2505619658f4a39360f2647df58bf5ee4ce6))

- **decision**: Honour the default routing fallback
  ([`1e55aa4`](https://github.com/gadz82/orchid/commit/1e55aa4b24353d14edaefe8cb308f93acc53a63b))

- **decision**: Inject providers through the runtime and lifecycle (P-007)
  ([`0fe6081`](https://github.com/gadz82/orchid/commit/0fe60817118257b6c36ba0492b50c0d6d03f6a41))

- **decision**: Register new points and add retrieval strategy (P-002)
  ([`7cdd22d`](https://github.com/gadz82/orchid/commit/7cdd22d11331f32d2f73c73db93ba1a408361b8f))

- **decision**: Widen routing context and add RAG strategy and graph controls
  ([`e58b14c`](https://github.com/gadz82/orchid/commit/e58b14cfc683477e30e653c14b08ac3bbf33ab23))

- **decision**: Wire skill providers for child agents
  ([`5dcc60a`](https://github.com/gadz82/orchid/commit/5dcc60a78f1ce5f695574d7f65bfad144933a18e))

- **delegation**: Add decision-backed external-agent delegation (P-009)
  ([`9ca554c`](https://github.com/gadz82/orchid/commit/9ca554cb80f752506f83d9f3a631c07ecfa39a53))

- **documents**: Add decision-backed ingestion selection (P-008)
  ([`1cbc4cd`](https://github.com/gadz82/orchid/commit/1cbc4cd8327031f30596833d0d1e997384645bdf))

- **events**: Add decision-backed event gate (P-007)
  ([`8b433d5`](https://github.com/gadz82/orchid/commit/8b433d59aa9c1bb1225b9b719e22819c8bc66454))

- **guardrails**: Add decision-backed guardrails (P-005)
  ([`b33886f`](https://github.com/gadz82/orchid/commit/b33886f78eb182efcfef04c2a166501e16cc603d))

- **memory**: Add decision-backed memory and summarisation (P-006)
  ([`3c038da`](https://github.com/gadz82/orchid/commit/3c038da6e0bc6b9e1a665d262f3aaf9215c938c6))

### Testing

- **decision**: Add YAML integration fixture and extension docs (P-010)
  ([`43369d7`](https://github.com/gadz82/orchid/commit/43369d7fcdca2faef1800b4ba16b3849d483b55a))


## v1.11.0 (2026-10-08)

### Features

- Orchid storage sqlite extraced from the core
  ([`4311811`](https://github.com/gadz82/orchid/commit/4311811e33c7a55771d7767133e7c9145bca3bc9))


## v1.10.0 (2026-09-15)

### Bug Fixes

- Skip indexing of error results in RAG dynamic ingestion
  ([`4f804c0`](https://github.com/gadz82/orchid/commit/4f804c03ffba55e625ba259f4420a7d9ae384a37))

### Features

- Add manual OAuth configuration support and MCP discovery enhancements
  ([`456e008`](https://github.com/gadz82/orchid/commit/456e00870305c78dea995a40fdd663237955c471))

- Clean up imports and add SQLite ingestion manifest migration
  ([`7a60856`](https://github.com/gadz82/orchid/commit/7a60856b02e5c9adc42284233029e2e17f4af258))

- Implement interrupt handling in LangGraph with checkpoint integration
  ([`12ed66a`](https://github.com/gadz82/orchid/commit/12ed66a24027ae1a5c6a3c1cfe24699478ddb286))

- Support split agent configuration and default MCP servers
  ([`2c73eff`](https://github.com/gadz82/orchid/commit/2c73effa588154b4c437a67384bc020827a08da9))


## v1.9.0 (2026-08-03)

### Features

- Add support for external-agent CLI tools
  ([`1db39c7`](https://github.com/gadz82/orchid/commit/1db39c7526e6c7be089b9be5cd9ff14cc947840e))


## v1.8.10 (2026-07-29)

### Bug Fixes

- Handle compatibility for `streamablehttp_client` imports across mcp versions
  ([`d381d19`](https://github.com/gadz82/orchid/commit/d381d190bb1644ea7d7fa22e41c48d7b42a0d8f8))

- Refine imports, type annotations, and exception handling
  ([`ee02cd7`](https://github.com/gadz82/orchid/commit/ee02cd77aef3f8063be976ab52291afc3860652b))

- Refine imports, type annotations, and exception handling
  ([`b047682`](https://github.com/gadz82/orchid/commit/b04768282559feae4eba8dd26bf0011061ae9796))

- Refine imports, type annotations, and exception handling
  ([`471a412`](https://github.com/gadz82/orchid/commit/471a4124c272334837549ab20ccc5527ab2fd123))

- Refine RAG query reformulation
  ([`e0b62ed`](https://github.com/gadz82/orchid/commit/e0b62edb8c669ca633e5dc2d0022a843a628ad61))

- Reorder imports for readability and consistency
  ([`eedd082`](https://github.com/gadz82/orchid/commit/eedd08237e88a2415bc5f276ced9ed0bf440621d))

- Simplify imports and add missing blank lines in tests
  ([`89fb936`](https://github.com/gadz82/orchid/commit/89fb936cb4ce6d2fc7c7dcd1e469167fefe1f105))


## v1.8.9 (2026-06-06)

### Bug Fixes

- Remove unused API fields from YAML-to-env mapping
  ([`c2967d1`](https://github.com/gadz82/orchid/commit/c2967d121ace3e0a5467ce295ae2560bc1a20190))


## v1.8.8 (2026-06-05)

### Bug Fixes

- Add CLI-specific RAG environment overrides to YAML configuration
  ([`596f41d`](https://github.com/gadz82/orchid/commit/596f41db5eea021d439a8109b557dc8bafebc017))

- Comprehensive unit tests for YAML-to-env mapping logic
  ([`6b651d0`](https://github.com/gadz82/orchid/commit/6b651d05efaf9ae010e25153a5d7a8e005f17b3a))

- Improve supervisor routing logic and add regression tests for dispatch behavior
  ([`788d9c7`](https://github.com/gadz82/orchid/commit/788d9c723f252c028d1edfb6492181b872d46716))

- Moved OrchidAuthContext from the graph state into LangGraph’s RunnableConfig. This fixes
  serialization errors ("not msgpack serializable"), prevents tokens from being checkpointed, and
  allows human-in-the-loop (resume()) calls to inject fresh, unexpired tokens.
  ([`38425dd`](https://github.com/gadz82/orchid/commit/38425dd5ee1578ab24c07531161c141bfca82c8d))


## v1.8.7 (2026-06-04)

### Bug Fixes

- Correct SQLite checkpointer construction to ensure usability and proper shutdown
  ([`0a0077c`](https://github.com/gadz82/orchid/commit/0a0077c31e86382072211a1f157de1600a4e584f))


## v1.8.6 (2026-06-01)

### Bug Fixes

- Support string `limit` values and pass `agents_config` to startup hooks
  ([`bf1022f`](https://github.com/gadz82/orchid/commit/bf1022f146b765b56abeda216083d82abf774a62))


## v1.8.5 (2026-05-31)

### Bug Fixes

- Add `_agents` property as backward-compatible alias for `OrchidLifecycle.agents`
  ([`9917af7`](https://github.com/gadz82/orchid/commit/9917af780ca769e2e354d4a4ee36fc16c6e2586f))


## v1.8.4 (2026-05-29)

### Bug Fixes

- Add `langchain-text-splitters` dependency to pyproject for text splitting support
  ([`7baa332`](https://github.com/gadz82/orchid/commit/7baa33233895cd0b34a9c17413c1c09573fd49a3))

- Add comprehensive unit tests for guardrails, memory types, skill detection, RAG memory, and
  truncation strategies
  ([`6eb9f52`](https://github.com/gadz82/orchid/commit/6eb9f52505e5646da90ad9690ced2a2ac0d23a73))

- Code reorg
  ([`a1831ee`](https://github.com/gadz82/orchid/commit/a1831eef3f1acf70f5c9b7677a52157c40e25d61))

- Introduce task-local skill depth tracking using `ContextVar`
  ([`a0ca3b2`](https://github.com/gadz82/orchid/commit/a0ca3b20192abee229cfaa7888e90daf99ef4d48))

- Remove legacy example config tests and improve support for configurable limits
  ([`47316de`](https://github.com/gadz82/orchid/commit/47316de5f31eb4e86c99e15c0b3a68d8eebfdf34))

- Skip APScheduler tests if APScheduler is not installed
  ([`a608faa`](https://github.com/gadz82/orchid/commit/a608faa799097ce9fa60b21c587e3c7b0c5ea3f4))


## v1.8.3 (2026-05-27)

### Bug Fixes

- Add `langgraph-checkpoint-sqlite` dependency to pyproject for SQLite checkpointing support
  ([`1ac677a`](https://github.com/gadz82/orchid/commit/1ac677a89d64743335df20fc9911655256e4615c))

- Add `upload_namespace` handling and enable signal-based content delegation
  ([`18bfd84`](https://github.com/gadz82/orchid/commit/18bfd846ad4c0539fef045e64bab9e6c267293ba))

- Add dependency matrix documentation across Orchid modules
  ([`53dc686`](https://github.com/gadz82/orchid/commit/53dc6862639da09c9a1dec4af36583801bc4e6d7))

- Disambiguate duplicate resource names in render capabilities; cache by URI instead of name
  ([`c5b9564`](https://github.com/gadz82/orchid/commit/c5b95645de0eeea713afe3c2c8f5765890d5b4e4))

- Persist and restore `_current_auth` in `_run_agent` to maintain state consistency
  ([`1a9f53a`](https://github.com/gadz82/orchid/commit/1a9f53a23485b9f95e4d108173e6dc1155d77cc2))

### Chores

- Remove Postgres event and queue backends; cleanup deprecated implementations
  ([`5982dc4`](https://github.com/gadz82/orchid/commit/5982dc4e165a20ba9fff02b5e2ac992ef3ef917e))

- Update documentation and code references to deprecate built-in PostgreSQL backends; standardize
  plugin-based integration
  ([`7d6836c`](https://github.com/gadz82/orchid/commit/7d6836c4df2376738649aea38d4c0e48b5b85ab3))

### Refactoring

- Centralize `sys.path` management and example package checks in tests
  ([`bf0fee9`](https://github.com/gadz82/orchid/commit/bf0fee9f3dd8bc84f126be693becfb6dd400be2d))

- Enhance plugin load logic and tooling behavior
  ([`2fbe30d`](https://github.com/gadz82/orchid/commit/2fbe30d9234b70641746d84db6dfda3efad04ba1))

- Introduce event-based lifecycle tracking in `_agentic_tool_loop`
  ([`600baa1`](https://github.com/gadz82/orchid/commit/600baa16f2c7427e54c27b4def77e2b84cae8d84))

- Migrate tool registry to `OrchidTool` abstraction for enhanced modularity
  ([`0feb138`](https://github.com/gadz82/orchid/commit/0feb138bc6287487dd7603c8c3ab4f2111fe6731))


## v1.8.2 (2026-05-22)

### Bug Fixes

- Handle missing `asyncpg` gracefully, add checks and raise ImportError with installation guidance
  ([`c67c131`](https://github.com/gadz82/orchid/commit/c67c131255936bd1cb594968c7f92a60f79a68c2))


## v1.8.1 (2026-05-22)

### Bug Fixes

- Add content source support with schema, registry, and tools; implement tests and memory
  persistence
  ([`d971ec6`](https://github.com/gadz82/orchid/commit/d971ec6ed8a5079c5eb3e906416ecbda885135af))


## v1.8.0 (2026-05-21)

### Features

- Agents configuration management in builtin database documentation, agents files.
  ([`b3d7113`](https://github.com/gadz82/orchid/commit/b3d7113487020e499d0a7f007979e6625805c4a3))


## v1.7.4 (2026-05-18)

### Bug Fixes

- Add InternalEmissionProducer for YAML-driven internal emissions, implement v002 migration for
  schema fixes, and update tests
  ([`db5f7a6`](https://github.com/gadz82/orchid/commit/db5f7a697dddf7a14478039b256624b50ad51545))

- Add Markdown and YAML config watcher tests, export config-related utilities, and refine imports
  ([`d46725d`](https://github.com/gadz82/orchid/commit/d46725d5112d56c44a1a1316efb649000afecef7))

- Modularize config watcher, introduce `OrchidConfigWatcherBase`, update related tests and imports
  ([`865483c`](https://github.com/gadz82/orchid/commit/865483c26e4942057519dfe227575bd212366c2d))

- Modularize config watcher, introduce `OrchidConfigWatcherBase`, update related tests and imports
  ([`cec960b`](https://github.com/gadz82/orchid/commit/cec960ba7b89d0ce2630f995b999f8db0f88196f))

- Remove redundant CLAUDE.md symlinks across modules [skip ci]
  ([`a96dc13`](https://github.com/gadz82/orchid/commit/a96dc135fe43f882415b2daf773e9077438a5715))

- Remove references to v002 migration in tests, align with unified v001 migration
  ([`453f546`](https://github.com/gadz82/orchid/commit/453f5461269a49b8134d57405320c17a4c8ed3b9))

- Remove unused `NamedVector` import and update query logic in Qdrant backend
  ([`1278822`](https://github.com/gadz82/orchid/commit/12788229b32df27ebbe05c32fd7dc25ddb3153b0))

- Remove unused v002 migration file as it is no longer required for schema management
  ([`bf81286`](https://github.com/gadz82/orchid/commit/bf81286187c674c9f8f5e0988e6f7fcff5562079))

- Update references to v002 migration, remove legacy test, and align schema with unified v001
  migration
  ([`38caa49`](https://github.com/gadz82/orchid/commit/38caa49ec8ef7d7b92d3346e47acf01204bd63b2))


## v1.7.3 (2026-05-13)

### Bug Fixes

- Add links to orchid-examples in READMEs across projects. [skip_ci]
  ([`b241e17`](https://github.com/gadz82/orchid/commit/b241e17c2213fc1b77076c76dcb73cf5c9f95d0c))

- Delegate conversation history extraction to helper function and implement cacheable MCP client
  ([`1b4388c`](https://github.com/gadz82/orchid/commit/1b4388ca002a7b24fc5b2e2118e20fea5780e90b))

- Modularize supervisor, agent, and config logic to improve readability, maintainability, and reuse
  ([`8c909b8`](https://github.com/gadz82/orchid/commit/8c909b8388507b3400c483a08b0ec7f6536c27b8))

- Refine imports, improve exception handling, remove `_wall_clock`, and migrate `_NamespaceData` to
  dataclass
  ([`5800122`](https://github.com/gadz82/orchid/commit/5800122bae45538c6d463db35d9795c83b6b5492))


## v1.7.2 (2026-05-13)

### Bug Fixes

- Extract shared tool utils into `tool_utils` for code reuse, simplify graph and agent logic, and
  standardize exception handling across modules
  ([`b458818`](https://github.com/gadz82/orchid/commit/b458818d0ba0dc013eb55b5476368584deb0fbf6))

### Chores

- Add GitHub Actions workflow to deploy orchid-website to GitHub Pages
  ([`0b2ba81`](https://github.com/gadz82/orchid/commit/0b2ba812e65df3acdf349df0544b3d4c4c1e6d6a))

- Add GitHub Actions workflow to deploy orchid-website to GitHub Pages
  ([`cb6fe40`](https://github.com/gadz82/orchid/commit/cb6fe4078ac7ecce65a8f561f77601b16cb09cff))

- Add GitHub Actions workflow to deploy orchid-website to GitHub Pages
  ([`17d8560`](https://github.com/gadz82/orchid/commit/17d856086c749d2437bbfb36627ffcc727577a50))

- Orchid github pages next application [skip_ci]
  ([`499e43a`](https://github.com/gadz82/orchid/commit/499e43afb344f7737e100125b805e465585c9162))

### Continuous Integration

- Bypass actions/configure-pages, hardcode BASE_PATH=/orchid [skip ci]
  ([`7e11849`](https://github.com/gadz82/orchid/commit/7e118495581eed42ece3528f63671c7a824b8d5b))


## v1.7.1 (2026-05-10)

### Bug Fixes

- Test imports error
  ([`ff32ad6`](https://github.com/gadz82/orchid/commit/ff32ad65aa4222c93c0c84ac64f0620581a84467))

### Refactoring

- **events**: Lazy-load PostgresSignalQueue and SQLiteSignalQueue to reduce import overhead
  ([`c63a0b3`](https://github.com/gadz82/orchid/commit/c63a0b322f459c469918d5d4f6f4ea0562c2ad06))

- **events**: Lazy-load PostgresSignalQueue and SQLiteSignalQueue to reduce import overhead
  ([`430849e`](https://github.com/gadz82/orchid/commit/430849ee9f7aa76d8377ac9960439ea65bb5930e))


## v1.7.0 (2026-05-10)

### Documentation

- Add Pollen and Bloom operator panel, in-chat progress, and CLI tools
  ([`43f675e`](https://github.com/gadz82/orchid/commit/43f675eb5e8bc557209664a0e70b41c34a43a1d1))

### Features

- Implement bloom event that can create a new chat for a specific user. DevBypassIdentityResolver
  and LangGraph invoker setup.
  ([`daa4900`](https://github.com/gadz82/orchid/commit/daa4900679d5c7ee67d34517f79fb1c5ebf08f62))

- **events**: Add proactive_chat support with fallback behavior and new chat creation logic
  ([`34b0cd2`](https://github.com/gadz82/orchid/commit/34b0cd21358150d006486e3e505d64aa4cd37cd5))

- **events**: Introduce BloomEventStream with generic channel API and chat-channel support
  ([`62257a0`](https://github.com/gadz82/orchid/commit/62257a0cbb449d2c8ac932be412e6300bf883fa4))

### Refactoring

- **docs**: Remove phased rollout references for streamlined documentation
  ([`cb08867`](https://github.com/gadz82/orchid/commit/cb088672764599c3b644cd0f5357836934f40523))

- **events**: Remove `HTTPIngestionProducer` from library and relocate to `orchid-api`
  ([`5cd9ccd`](https://github.com/gadz82/orchid/commit/5cd9ccd385810ee2107fc179d542ca7f7eea6253))


## v1.6.0 (2026-05-05)

### Features

- **rag**: Add hybrid retrieval strategy with RRF and linear fusion, custom sparse encoders, and
  integration tests
  ([`2a301dc`](https://github.com/gadz82/orchid/commit/2a301dca07537356fbd5b9ee113cf0ddb288ff8e))

- **rag**: Enhance dynamic RAG injection with configurable ingestion strategies and metadata filters
  ([`e4261fc`](https://github.com/gadz82/orchid/commit/e4261fc4979dc400dd97fdfbe74f163f766b5fd1))

- **rag**: Introduce advanced query context transformers and hierarchical ingestion strategies
  ([`a71a6e3`](https://github.com/gadz82/orchid/commit/a71a6e3ee16805bd66d658fbf58a6d6b7d8af204))

- **rag**: Introduce GraphRAGRetrieval with entity resolution, multi-hop traversal, and vector
  fusion
  ([`a42d3d9`](https://github.com/gadz82/orchid/commit/a42d3d95ae4c316f9c61628fed3ac1f19ecd5012))


## v1.5.0 (2026-05-04)

### Bug Fixes

- Add SSE handling for mini-agent lifecycle events and token stream suppression
  ([`e703a0c`](https://github.com/gadz82/orchid/commit/e703a0c568723b1075ac19772ceebfda9dbcb081))

### Features

- **agents**: Add mini-agent schema, decomposer, and runtime node with tests
  ([`39d623a`](https://github.com/gadz82/orchid/commit/39d623a31c7c642445d3c38ab4cded2bac292556))

- **agents**: Parallel tool-call dispatch within one agentic round
  ([`680910c`](https://github.com/gadz82/orchid/commit/680910c240fb3fe96d9d2e0b639845e7d8fa93c1))

- **agents**: Refactor mini-agent decomposer hook to graph-level for simpler integration
  ([`b76705f`](https://github.com/gadz82/orchid/commit/b76705fadd3e6919d9ed202a6814320366f405c4))


## v1.4.0 (2026-04-29)

### Bug Fixes

- Update documentation, tests, agent files and configs.
  ([`8a2da5d`](https://github.com/gadz82/orchid/commit/8a2da5d12947d961cee635e3cfe6d7ac18792ea7))

### Features

- Add mcp support and auth configuration management for sub-agent mcp servers
  ([`2773ea3`](https://github.com/gadz82/orchid/commit/2773ea3c253fef79d1ff4c4941cb08976e4bf899))

- Add multi-tenant domain support for upstream OAuth configuration and token exchange methods
  ([`ee12368`](https://github.com/gadz82/orchid/commit/ee12368f8b1d15cafd4c4e9e1764fa225ae8e763))

- Add performance instrumentation and configuration refinements across agent modules
  ([`77e301d`](https://github.com/gadz82/orchid/commit/77e301db1cb3fcb7d0b8af20060bfc43ff1d4c95))

- Add upstream IdP token support for gateway OAuth states.
  ([`731db0e`](https://github.com/gadz82/orchid/commit/731db0e820ebeb24b6e745f5796ef10f66e9ab26))

- Extend LLM provider support, add API key configuration, and implement expired token cleanup
  ([`9dab385`](https://github.com/gadz82/orchid/commit/9dab385acff2e592a2f04e42894e2386f03b8447))

- Introduce capability cache lifecycle management and proactive session warming.
  ([`64607ed`](https://github.com/gadz82/orchid/commit/64607ed18b88ce8c9bc01f7eadbe57b8707f2774))

- Mcp discovery add auth config
  ([`eca1378`](https://github.com/gadz82/orchid/commit/eca13781b26a18ee3f6735e892d33f2706581b33))

- Mcp oauth discovery moved to api
  ([`2dd5921`](https://github.com/gadz82/orchid/commit/2dd5921c43366dd24f39d106fde5cd66c8414a8a))

- Mcp oauth management in orchid db
  ([`4b2be21`](https://github.com/gadz82/orchid/commit/4b2be21400bb0cf9650299b5ebea08f9b3682e6b))


## v1.3.6 (2026-04-22)

### Bug Fixes

- Mcp oauth discovery, implementation of 2025-03-26 spec flow compliance.
  ([`195116a`](https://github.com/gadz82/orchid/commit/195116af684ae6b7cf4ec12eecb3427ad0d0bb95))


## v1.3.5 (2026-04-22)

### Bug Fixes

- Mcp oauth management fixes to support http mcp oauth configuration.
  ([`1cc8752`](https://github.com/gadz82/orchid/commit/1cc87521d695b62350cc4bb877943c714ff2a00d))


## v1.3.4 (2026-04-22)

### Bug Fixes

- Batch embedding limits for main providers.
  ([`7f143ef`](https://github.com/gadz82/orchid/commit/7f143ef15016debde6debd90d0abeb698731e4c0))


## v1.3.3 (2026-04-21)

### Bug Fixes

- Missing mcp_token_store property accessor
  ([`e12413d`](https://github.com/gadz82/orchid/commit/e12413da193b3ed5410da3e9c1355385e879fdb9))


## v1.3.2 (2026-04-21)

### Bug Fixes

- Add beta disclaimer to highlight work-in-progress status and fixing pipeline pypa behaviour on
  release phase.
  ([`8a18b9a`](https://github.com/gadz82/orchid/commit/8a18b9a4cee81666abe02d67e5c588712f039f0d))


## v1.3.1 (2026-04-20)

### Bug Fixes

- **persistence**: Enable integrator-defined migrations support
  ([`886498f`](https://github.com/gadz82/orchid/commit/886498f688fffe5cc6fb4fbef97803e264219299))


## v1.3.0 (2026-04-17)

### Bug Fixes

- Improve structured output routing for small models
  ([`ca5f591`](https://github.com/gadz82/orchid/commit/ca5f5919efbfee263ce0e6e62ecd5bf68b4348e7))

### Continuous Integration

- Grant pull-requests: write permission to the test job
  ([`d097460`](https://github.com/gadz82/orchid/commit/d097460c793ba27e296560c3a29c0d7f650f2bcd))

### Features

- Add configurable LLM fallback models
  ([`5eccf9c`](https://github.com/gadz82/orchid/commit/5eccf9cfc451c4d164af973938980a4ed746a90f))

- Add HITL tool approval and LangChain tool wrappers
  ([`6e09f6b`](https://github.com/gadz82/orchid/commit/6e09f6bc540891fb530ea30ea9b2f3be82ccc452))

- Add LangGraph checkpointer integration for state persistence
  ([`18cc43c`](https://github.com/gadz82/orchid/commit/18cc43cfc2d6493b9101a1246175408cfef8c8ba))

- Add LLM retry_attempts for transient error handling
  ([`735c410`](https://github.com/gadz82/orchid/commit/735c410ee08f6313fcdd9dce7b1e7c619bf87709))

- Add multi-query RAG and parent-child chunking
  ([`eccfd78`](https://github.com/gadz82/orchid/commit/eccfd78f56fbbd62bbf832ef90b6b13e75136ecb))

- Add OrchidMetricsHandler for observability
  ([`2bd283a`](https://github.com/gadz82/orchid/commit/2bd283a5bb813de4c6ffc4d406efc430a410fa4c))

- Add query reformulation for better RAG and tool search
  ([`58076d4`](https://github.com/gadz82/orchid/commit/58076d45ed9a60808dfbe6bd7a2c5444f5308f5b))

- Add resume endpoint to support HITL tool approval
  ([`2aec667`](https://github.com/gadz82/orchid/commit/2aec6670d1c95a414286cf78dd2685ca866f7eaf))

- Add shared hooks and utilities for CLI and frontend
  ([`d587e1e`](https://github.com/gadz82/orchid/commit/d587e1e4cff2cff256a8eb37fc752079c03a7ab7))

- Add streaming_enabled config to SupervisorConfig
  ([`c08b562`](https://github.com/gadz82/orchid/commit/c08b562c53bb0eadd357f88315dbe10a7a163fc8))

- Enable LLM response caching and add configuration tests
  ([`27835f2`](https://github.com/gadz82/orchid/commit/27835f26567a537940a95f322a74829209592243))

- Remove dead LLMProvider and LiteLLMProvider files
  ([`8585799`](https://github.com/gadz82/orchid/commit/8585799b2c9f1397ecd83284cc7ca935a1db92f5))

- Replace custom chunker with LangChain splitter
  ([`c06fc16`](https://github.com/gadz82/orchid/commit/c06fc1684782fd4aac97320d52e4c03930c042ef))

- Replace Embedder ABC with LangChain Embeddings
  ([`efaeaf6`](https://github.com/gadz82/orchid/commit/efaeaf63707a2a2ca5960561ceed4e5b607a654a))

- Replace LLMProvider with LangChain BaseChatModel
  ([`b489c78`](https://github.com/gadz82/orchid/commit/b489c78e8f231f4a67bc5b9aa3f2ee890e1995cc))

- Replace Orchid Document with LangChain Document
  ([`4154364`](https://github.com/gadz82/orchid/commit/4154364b59fd95236503767804f959e6025c0fa6))

- Update AGENTS.md docs for LangChain integration
  ([`0bec1d0`](https://github.com/gadz82/orchid/commit/0bec1d0b6fef09ddbaf180f4f16e747924369010))

- Use structured output for supervisor routing decisions
  ([`7b61fc1`](https://github.com/gadz82/orchid/commit/7b61fc12d4f3e755d92e5a68f2f55540d1bf98ad))

- **client**: Add OrchidClient with invoke/resume/stream
  ([`bc5b268`](https://github.com/gadz82/orchid/commit/bc5b268c006d3c6fc9f8c9a85ce1ce5f7f2f8af6))

### Refactoring

- Centralize helpers and streamline PKCE OAuth flow
  ([`a39798b`](https://github.com/gadz82/orchid/commit/a39798b9a2f5bce8b2f727423a186301c546e4fd))

- Delegate GenericAgent tool loop to AgenticLoop
  ([`bbf6cc1`](https://github.com/gadz82/orchid/commit/bbf6cc1b4aa18d0ad26deabbdfe9884fa7f5a8e0))

- Improve history handling, timeouts, and RAG robustness
  ([`b1dba20`](https://github.com/gadz82/orchid/commit/b1dba20836cb281b1c6e9c3bc844c054039fba86))

- Streamline client/bootstrap and expand test coverage
  ([`683c4c0`](https://github.com/gadz82/orchid/commit/683c4c07f60140aca57af8403e39c2eca6f18c2c))

### Testing

- Add HITL tool approval tests
  ([`2aec667`](https://github.com/gadz82/orchid/commit/2aec6670d1c95a414286cf78dd2685ca866f7eaf))


## v1.2.14 (2026-04-15)

### Bug Fixes

- Add MCPTokenStore implementation for OAuth token persistence
  ([`8938d33`](https://github.com/gadz82/orchid/commit/8938d336cfbe9d6109e772c45de11a4e07ffad8b))

- Add support for per-server MCP authentication configuration
  ([`87c0bb9`](https://github.com/gadz82/orchid/commit/87c0bb900ab72a308d67aa88e26f5e4d68950692))

- Add support for per-server MCP authentication configuration
  ([`15d1ca2`](https://github.com/gadz82/orchid/commit/15d1ca2da18d62271823a79c76ad59af2e457f86))

- Handle MCPAuthRequiredError for improved OAuth error isolation
  ([`3171508`](https://github.com/gadz82/orchid/commit/3171508c258548717e5ac85a76fc407fff16b8aa))

- Inject MCP auth status into routing logic for improved agent routing decisions
  ([`33b424b`](https://github.com/gadz82/orchid/commit/33b424bafaf8accb364ee4653ecf496797eb4bf0))

- Introduce MCPAuthRegistry for OAuth server management
  ([`e9bb5f4`](https://github.com/gadz82/orchid/commit/e9bb5f4809f578a4c563643b68f840e635440456))

- Managed per-server OAuth token management and tests
  ([`62ebba2`](https://github.com/gadz82/orchid/commit/62ebba2613dc3081f238c3b46a613b8a13b74521))


## v1.2.13 (2026-04-14)

### Bug Fixes

- Remove deprecated backward compatibility for runtime and import utilities
  ([`b139f61`](https://github.com/gadz82/orchid/commit/b139f610e6da7d1767dad1710042ac168ad88f43))


## v1.2.12 (2026-04-14)

### Bug Fixes

- Enhance error handling across MCP tools and servers with graceful degradation
  ([`f66d204`](https://github.com/gadz82/orchid/commit/f66d20477277f552f0e09a7285b4d6ae5c03d93a))


## v1.2.11 (2026-04-14)

### Bug Fixes

- Restructure GenericAgent tool-calling pipeline to enhance agentic loop consolidation
  ([`c0188a3`](https://github.com/gadz82/orchid/commit/c0188a3714e000bd5c18369285d1ebbe9a99146f))


## v1.2.10 (2026-04-14)

### Bug Fixes

- Implement multi-turn LLM tool loop with max turn limit and enhanced test coverage
  ([`9f57288`](https://github.com/gadz82/orchid/commit/9f57288447d70a5317fe9de0070fb7670b1d7400))


## v1.2.9 (2026-04-14)

### Bug Fixes

- Improve LLM-driven tool execution with parameter handling and test coverage
  ([`e7cac72`](https://github.com/gadz82/orchid/commit/e7cac7254949b04e7dbbd7cafd0edb80949c2263))


## v1.2.8 (2026-04-14)

### Bug Fixes

- Built-in tools args propagation fix.
  ([`6cec1d5`](https://github.com/gadz82/orchid/commit/6cec1d5184a8df8fc12c23ec129469d4b3835078))


## v1.2.7 (2026-04-14)

### Bug Fixes

- Built-in tools args propagation fix.
  ([`b6b0db0`](https://github.com/gadz82/orchid/commit/b6b0db0a7bf36b404fa96e9f0e1ce0e3a2f8672a))


## v1.2.6 (2026-04-14)

### Bug Fixes

- Built-in tools auth context propagation.
  ([`9633a12`](https://github.com/gadz82/orchid/commit/9633a12155a66a01c69063fb094b4d4b348edf58))


## v1.2.5 (2026-04-14)

### Bug Fixes

- Built-in tools parameter declarations in config.
  ([`b8dc60f`](https://github.com/gadz82/orchid/commit/b8dc60f226ffb3b2e637af8501b25ef89e284ff3))


## v1.2.4 (2026-04-14)

### Bug Fixes

- Prompt chain optimization and configuration parameters.
  ([`ef72430`](https://github.com/gadz82/orchid/commit/ef7243058f7a3e021c81cb5774037848ad057751))


## v1.2.3 (2026-04-13)

### Bug Fixes

- Tools result context injection.
  ([`3de8efc`](https://github.com/gadz82/orchid/commit/3de8efcd628014947d879fdbe48458ad78ec9baf))


## v1.2.2 (2026-04-13)

### Bug Fixes

- Coversation context optimization.
  ([`5dfbe5f`](https://github.com/gadz82/orchid/commit/5dfbe5f2f13c86cf39090d926c8b904c6b00dc29))


## v1.2.1 (2026-04-13)

### Bug Fixes

- Removing external dependencies and improving error handling and final outcome for the user.
  ([`8408fe2`](https://github.com/gadz82/orchid/commit/8408fe2bed57698650da3a5a4d68897250447277))


## v1.2.0 (2026-04-13)

### Features

- Orchid version bump
  ([`66dea75`](https://github.com/gadz82/orchid/commit/66dea75623a1898b761b81b1b870ddc28b3ff2a4))


## v1.0.0 (2026-04-13)

- Initial Release

## v1.1.1 (2026-04-10)

### Bug Fixes

- Remove useless Dockerfiles for orchid and orchid-api
  ([`19476b4`](https://github.com/gadz82/orchid/commit/19476b4882ce36ef231353da0c570340dfb4f6b7))


## v1.1.0 (2026-04-10)

### Bug Fixes

- Update import paths and ensure version consistency after package rename to `orchid_ai`
  ([`f6838fe`](https://github.com/gadz82/orchid/commit/f6838fe87a7757950252b30f90fdc819d904d4c6))

- **core**: Rename package root dir.
  ([`c115975`](https://github.com/gadz82/orchid/commit/c11597518f393b16973f5775ddb7d4fd319a7a28))

### Features

- Update package name from `orchid` to `orchid-ai` and adjust versioning consistency
  ([`1156c4a`](https://github.com/gadz82/orchid/commit/1156c4a28334e265592cd217cb585fcbc7d9f7d9))


## v1.0.0 (2026-04-10)

- Initial Release
