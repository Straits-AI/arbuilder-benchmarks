from __future__ import annotations

"""Static list of all 19 ARBuilder MCP tool definitions in OpenAI function-calling format."""

_PARENT_CHAIN_ENUM = [
    "arbitrum-one",
    "arbitrum-sepolia",
    "ethereum-mainnet",
    "ethereum-sepolia",
]

ARBUILDER_TOOL_DEFINITIONS: list[dict] = [
    # -------------------------------------------------------------------------
    # M1 Stylus (6 tools)
    # -------------------------------------------------------------------------
    {
        "type": "function",
        "function": {
            "name": "get_stylus_context",
            "description": (
                "Retrieve relevant Arbitrum Stylus documentation and code examples "
                "from the knowledge base to answer questions or assist code generation."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search query to retrieve relevant Stylus context.",
                    },
                    "n_results": {
                        "type": "integer",
                        "description": "Number of results to return.",
                        "default": 5,
                    },
                    "content_type": {
                        "type": "string",
                        "enum": ["all", "docs", "code"],
                        "description": "Filter results by content type.",
                    },
                    "rerank": {
                        "type": "boolean",
                        "description": "Whether to rerank results for relevance.",
                        "default": True,
                    },
                    "target_version": {
                        "type": "string",
                        "description": "Target Stylus SDK version to filter context.",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "generate_stylus_code",
            "description": (
                "Generate Arbitrum Stylus smart contract code in Rust based on a "
                "natural-language prompt, optionally targeting a specific contract type."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "prompt": {
                        "type": "string",
                        "description": "Description of the smart contract to generate.",
                    },
                    "context_query": {
                        "type": "string",
                        "description": "Optional query to retrieve additional context before generation.",
                    },
                    "contract_type": {
                        "type": "string",
                        "enum": ["erc20", "erc721", "erc1155", "custom"],
                        "description": "Token standard or contract type to generate.",
                    },
                    "include_tests": {
                        "type": "boolean",
                        "description": "Whether to include test scaffolding in the output.",
                        "default": False,
                    },
                    "temperature": {
                        "type": "number",
                        "description": "Sampling temperature for code generation.",
                        "default": 0.2,
                    },
                    "target_version": {
                        "type": "string",
                        "description": "Target Stylus SDK version for the generated code.",
                    },
                    "cargo_toml": {
                        "type": "string",
                        "description": "Contents of Cargo.toml to use as context for dependency resolution.",
                    },
                },
                "required": ["prompt"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "ask_stylus",
            "description": (
                "Answer questions about Arbitrum Stylus concepts, debugging, "
                "comparisons with Solidity, or how-to guides."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "question": {
                        "type": "string",
                        "description": "The question to answer about Arbitrum Stylus.",
                    },
                    "code_context": {
                        "type": "string",
                        "description": "Optional Rust/Stylus code snippet relevant to the question.",
                    },
                    "question_type": {
                        "type": "string",
                        "enum": ["concept", "debugging", "comparison", "howto", "general"],
                        "description": "Category of the question.",
                        "default": "general",
                    },
                    "target_version": {
                        "type": "string",
                        "description": "Target Stylus SDK version for the answer.",
                    },
                },
                "required": ["question"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "generate_tests",
            "description": (
                "Generate tests for an Arbitrum Stylus smart contract using the "
                "specified test framework and test types."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "contract_code": {
                        "type": "string",
                        "description": "The Stylus/Rust contract code to generate tests for.",
                    },
                    "test_framework": {
                        "type": "string",
                        "enum": ["rust_native", "foundry", "hardhat"],
                        "description": "Testing framework to use.",
                        "default": "rust_native",
                    },
                    "test_types": {
                        "type": "array",
                        "items": {
                            "type": "string",
                            "enum": ["unit", "integration", "fuzz"],
                        },
                        "description": "Types of tests to generate.",
                        "default": ["unit"],
                    },
                    "coverage_focus": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Specific functions or behaviours to prioritize in test coverage.",
                    },
                },
                "required": ["contract_code"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_workflow",
            "description": (
                "Retrieve step-by-step workflow instructions for building, deploying, "
                "testing, or operating Arbitrum Stylus contracts on a target network."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "workflow_type": {
                        "type": "string",
                        "enum": ["build", "deploy", "test", "cli_reference", "networks", "all"],
                        "description": "The workflow or reference to retrieve.",
                    },
                    "network": {
                        "type": "string",
                        "enum": [
                            "arbitrum_sepolia",
                            "arbitrum_one",
                            "arbitrum_nova",
                            "local",
                        ],
                        "description": "Target network for the workflow.",
                        "default": "arbitrum_sepolia",
                    },
                    "include_troubleshooting": {
                        "type": "boolean",
                        "description": "Whether to include troubleshooting tips.",
                        "default": True,
                    },
                },
                "required": ["workflow_type"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "validate_stylus_code",
            "description": (
                "Validate Arbitrum Stylus Rust contract code for correctness, "
                "common pitfalls, and compatibility with the Stylus SDK."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {
                        "type": "string",
                        "description": "The Stylus/Rust contract code to validate.",
                    },
                    "cargo_toml": {
                        "type": "string",
                        "description": "Contents of Cargo.toml for dependency validation.",
                    },
                },
                "required": ["code"],
            },
        },
    },
    # -------------------------------------------------------------------------
    # M2 SDK / Bridge (3 tools)
    # -------------------------------------------------------------------------
    {
        "type": "function",
        "function": {
            "name": "generate_bridge_code",
            "description": (
                "Generate TypeScript/JavaScript code for bridging ETH or ERC-20 tokens "
                "between Ethereum and Arbitrum layers using the Arbitrum SDK."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "bridge_type": {
                        "type": "string",
                        "enum": [
                            "eth_deposit",
                            "eth_deposit_to",
                            "eth_withdraw",
                            "erc20_deposit",
                            "erc20_withdraw",
                            "eth_l1_l3",
                            "erc20_l1_l3",
                        ],
                        "description": "The type of bridge operation to generate code for.",
                    },
                    "amount": {
                        "type": "string",
                        "description": "Amount of ETH or tokens to bridge (as a string to avoid precision loss).",
                        "default": "0.1",
                    },
                    "token_address": {
                        "type": "string",
                        "description": "L1 ERC-20 token contract address (required for ERC-20 bridge operations).",
                    },
                    "destination_address": {
                        "type": "string",
                        "description": "Recipient address on the destination chain.",
                    },
                },
                "required": ["bridge_type"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "generate_messaging_code",
            "description": (
                "Generate TypeScript/JavaScript code for cross-chain messaging between "
                "L1 and L2 using Arbitrum's retryable tickets and outbox mechanisms."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "message_type": {
                        "type": "string",
                        "enum": ["l1_to_l2", "l2_to_l1", "l2_to_l1_claim", "check_status"],
                        "description": "The cross-chain message pattern to generate.",
                    },
                    "include_example": {
                        "type": "boolean",
                        "description": "Whether to include a runnable example alongside the generated code.",
                        "default": True,
                    },
                },
                "required": ["message_type"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "ask_bridging",
            "description": (
                "Answer questions about Arbitrum bridging, cross-chain messaging, "
                "the Arbitrum SDK, and related concepts."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "question": {
                        "type": "string",
                        "description": "The bridging or SDK question to answer.",
                    },
                    "include_code_example": {
                        "type": "boolean",
                        "description": "Whether to include a code example in the answer.",
                        "default": False,
                    },
                },
                "required": ["question"],
            },
        },
    },
    # -------------------------------------------------------------------------
    # M3 dApp (5 tools)
    # -------------------------------------------------------------------------
    {
        "type": "function",
        "function": {
            "name": "generate_backend",
            "description": (
                "Generate backend API server code (NestJS or Express) for a dApp "
                "that interacts with Arbitrum Stylus smart contracts."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "prompt": {
                        "type": "string",
                        "description": "Description of the backend to generate.",
                    },
                    "framework": {
                        "type": "string",
                        "enum": ["nestjs", "express"],
                        "description": "Backend framework to use.",
                        "default": "nestjs",
                    },
                    "template": {
                        "type": "string",
                        "enum": [
                            "nestjs_stylus",
                            "express_stylus",
                            "nestjs_graphql",
                            "api_gateway",
                        ],
                        "description": "Starter template to base the backend on.",
                    },
                    "contract_abi": {
                        "type": "string",
                        "description": "ABI JSON of the smart contract to integrate.",
                    },
                    "contract_address": {
                        "type": "string",
                        "description": "Deployed contract address to target.",
                    },
                    "include_tests": {
                        "type": "boolean",
                        "description": "Whether to include unit/integration test stubs.",
                        "default": False,
                    },
                },
                "required": ["prompt"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "generate_frontend",
            "description": (
                "Generate frontend React/Next.js code for a dApp that connects to "
                "Arbitrum Stylus smart contracts using wagmi and viem."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "prompt": {
                        "type": "string",
                        "description": "Description of the frontend UI to generate.",
                    },
                    "template": {
                        "type": "string",
                        "enum": [
                            "nextjs_wagmi",
                            "daisyui_components",
                            "contract_dashboard",
                            "token_interface",
                        ],
                        "description": "Starter template to base the frontend on.",
                    },
                    "contract_abi": {
                        "type": "string",
                        "description": "ABI JSON of the smart contract to integrate.",
                    },
                    "contract_address": {
                        "type": "string",
                        "description": "Deployed contract address to target.",
                    },
                    "ui_framework": {
                        "type": "string",
                        "enum": ["tailwind", "daisyui"],
                        "description": "CSS/UI framework to use.",
                        "default": "daisyui",
                    },
                },
                "required": ["prompt"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "generate_indexer",
            "description": (
                "Generate a blockchain indexer (e.g., using The Graph or a custom "
                "solution) to index events from an Arbitrum Stylus smart contract."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "prompt": {
                        "type": "string",
                        "description": "Description of the indexer to generate.",
                    },
                    "template": {
                        "type": "string",
                        "enum": ["erc20", "erc721", "defi", "custom"],
                        "description": "Indexer template to use as a starting point.",
                    },
                    "contract_address": {
                        "type": "string",
                        "description": "Contract address to index events from.",
                    },
                    "contract_abi": {
                        "type": "string",
                        "description": "ABI JSON of the contract to index.",
                    },
                    "start_block": {
                        "type": "integer",
                        "description": "Block number to start indexing from.",
                        "default": 0,
                    },
                    "network": {
                        "type": "string",
                        "enum": ["arbitrum-one", "arbitrum-sepolia"],
                        "description": "Target Arbitrum network to index.",
                        "default": "arbitrum-sepolia",
                    },
                },
                "required": ["prompt"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "generate_oracle",
            "description": (
                "Generate Chainlink oracle integration code (price feeds, VRF, "
                "Automation, or Functions) for use with Arbitrum Stylus contracts."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "prompt": {
                        "type": "string",
                        "description": "Description of the oracle integration to generate.",
                    },
                    "oracle_type": {
                        "type": "string",
                        "enum": ["price_feed", "vrf", "automation", "functions"],
                        "description": "Type of Chainlink oracle to integrate.",
                    },
                    "network": {
                        "type": "string",
                        "enum": ["arbitrum", "arbitrumSepolia"],
                        "description": "Target Arbitrum network.",
                        "default": "arbitrumSepolia",
                    },
                    "include_stylus": {
                        "type": "boolean",
                        "description": "Whether to include a Stylus (Rust) contract alongside the oracle.",
                        "default": False,
                    },
                    "include_frontend": {
                        "type": "boolean",
                        "description": "Whether to include a frontend UI for the oracle integration.",
                        "default": True,
                    },
                },
                "required": ["prompt"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "orchestrate_dapp",
            "description": (
                "Orchestrate full-stack dApp generation by coordinating contract, "
                "backend, frontend, indexer, and oracle components in a single request."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "prompt": {
                        "type": "string",
                        "description": "High-level description of the dApp to build.",
                    },
                    "components": {
                        "type": "array",
                        "items": {
                            "type": "string",
                            "enum": ["contract", "backend", "frontend", "indexer", "oracle"],
                        },
                        "description": "dApp components to generate.",
                        "default": ["contract", "backend", "frontend"],
                    },
                    "network": {
                        "type": "string",
                        "enum": ["arbitrum", "arbitrumSepolia"],
                        "description": "Target Arbitrum network.",
                        "default": "arbitrumSepolia",
                    },
                    "backend_framework": {
                        "type": "string",
                        "enum": ["nestjs", "express"],
                        "description": "Backend framework to use.",
                        "default": "nestjs",
                    },
                    "contract_type": {
                        "type": "string",
                        "enum": ["counter", "token", "nft", "defi", "custom"],
                        "description": "Type of smart contract at the core of the dApp.",
                        "default": "custom",
                    },
                    "include_tests": {
                        "type": "boolean",
                        "description": "Whether to include tests for all generated components.",
                        "default": False,
                    },
                },
                "required": ["prompt"],
            },
        },
    },
    # -------------------------------------------------------------------------
    # M4 Orbit (5 tools)
    # -------------------------------------------------------------------------
    {
        "type": "function",
        "function": {
            "name": "generate_orbit_config",
            "description": (
                "Generate configuration files for deploying a custom Arbitrum Orbit "
                "chain, including chain parameters and genesis settings."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "prompt": {
                        "type": "string",
                        "description": "Description of the Orbit chain configuration to generate.",
                    },
                    "chain_id": {
                        "type": "integer",
                        "description": "Chain ID for the new Orbit chain.",
                        "default": 412346,
                    },
                    "owner": {
                        "type": "string",
                        "description": "Owner address of the Orbit chain.",
                    },
                    "is_anytrust": {
                        "type": "boolean",
                        "description": "Whether the chain uses AnyTrust data availability.",
                        "default": False,
                    },
                    "native_token": {
                        "type": "string",
                        "description": "ERC-20 token address to use as the native gas token (omit for ETH).",
                    },
                    "parent_chain": {
                        "type": "string",
                        "enum": _PARENT_CHAIN_ENUM,
                        "description": "Parent chain the Orbit chain settles to.",
                        "default": "arbitrum-sepolia",
                    },
                },
                "required": ["prompt"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "generate_orbit_deployment",
            "description": (
                "Generate deployment scripts and configuration for launching an "
                "Arbitrum Orbit chain, including rollup contracts and token bridge."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "prompt": {
                        "type": "string",
                        "description": "Description of the Orbit deployment to generate.",
                    },
                    "deployment_type": {
                        "type": "string",
                        "enum": ["rollup", "token_bridge", "full"],
                        "description": "Scope of deployment to generate.",
                        "default": "rollup",
                    },
                    "validators": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "List of validator addresses to include in the deployment.",
                    },
                    "batch_posters": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "List of batch poster addresses to include in the deployment.",
                    },
                    "native_token": {
                        "type": "string",
                        "description": "ERC-20 token address to use as the native gas token (omit for ETH).",
                    },
                    "parent_chain": {
                        "type": "string",
                        "enum": _PARENT_CHAIN_ENUM,
                        "description": "Parent chain the Orbit chain settles to.",
                        "default": "arbitrum-sepolia",
                    },
                    "rollup_version": {
                        "type": "string",
                        "enum": ["v2.1", "v3.1"],
                        "description": "Nitro rollup contract version to deploy.",
                        "default": "v3.1",
                    },
                    "chain_id": {
                        "type": "integer",
                        "description": "Chain ID of the new Orbit chain.",
                        "default": 412346,
                    },
                    "is_anytrust": {
                        "type": "boolean",
                        "description": "Whether the chain uses AnyTrust data availability.",
                        "default": False,
                    },
                    "rollup_address": {
                        "type": "string",
                        "description": "Existing rollup contract address (for token_bridge deployments).",
                    },
                },
                "required": ["prompt"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "generate_validator_setup",
            "description": (
                "Generate scripts and instructions for managing validators, batch posters, "
                "and keysets on an Arbitrum Orbit chain."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "prompt": {
                        "type": "string",
                        "description": "Description of the validator setup task.",
                    },
                    "action": {
                        "type": "string",
                        "enum": ["list", "add", "remove"],
                        "description": "Action to perform on validators/batch posters.",
                        "default": "list",
                    },
                    "target": {
                        "type": "string",
                        "enum": ["validator", "batch_poster", "keyset"],
                        "description": "Entity type to manage.",
                        "default": "validator",
                    },
                    "addresses": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Addresses to add or remove (for add/remove actions).",
                    },
                    "rollup_address": {
                        "type": "string",
                        "description": "Rollup contract address of the Orbit chain.",
                    },
                    "sequencer_inbox": {
                        "type": "string",
                        "description": "Sequencer inbox contract address of the Orbit chain.",
                    },
                    "parent_chain": {
                        "type": "string",
                        "enum": _PARENT_CHAIN_ENUM,
                        "description": "Parent chain the Orbit chain settles to.",
                        "default": "arbitrum-sepolia",
                    },
                },
                "required": ["prompt"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "ask_orbit",
            "description": (
                "Answer questions about Arbitrum Orbit chain deployment, configuration, "
                "validation, troubleshooting, and general operations."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "question": {
                        "type": "string",
                        "description": "The Orbit-related question to answer.",
                    },
                    "question_type": {
                        "type": "string",
                        "enum": [
                            "general",
                            "deployment",
                            "config",
                            "validator",
                            "troubleshooting",
                        ],
                        "description": "Category of the question.",
                        "default": "general",
                    },
                },
                "required": ["question"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "orchestrate_orbit",
            "description": (
                "Orchestrate the end-to-end setup of an Arbitrum Orbit chain by "
                "coordinating configuration, deployment, and validator setup in one request."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "prompt": {
                        "type": "string",
                        "description": "High-level description of the Orbit chain to set up.",
                    },
                    "chain_name": {
                        "type": "string",
                        "description": "Human-readable name for the new Orbit chain.",
                        "default": "my-orbit-chain",
                    },
                    "chain_id": {
                        "type": "integer",
                        "description": "Chain ID for the new Orbit chain.",
                        "default": 412346,
                    },
                    "is_anytrust": {
                        "type": "boolean",
                        "description": "Whether the chain uses AnyTrust data availability.",
                        "default": False,
                    },
                    "native_token": {
                        "type": "string",
                        "description": "ERC-20 token address to use as the native gas token (omit for ETH).",
                    },
                    "parent_chain": {
                        "type": "string",
                        "enum": _PARENT_CHAIN_ENUM,
                        "description": "Parent chain the Orbit chain settles to.",
                        "default": "arbitrum-sepolia",
                    },
                    "validators": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Initial validator addresses for the Orbit chain.",
                    },
                    "batch_posters": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Initial batch poster addresses for the Orbit chain.",
                    },
                },
                "required": ["prompt"],
            },
        },
    },
]
