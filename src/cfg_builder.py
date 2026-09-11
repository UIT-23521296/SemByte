# File: src/cfg_builder.py
from pyevmasm import disassemble_all
import networkx as nx
import numpy as np

class EVMCFGBuilder:
    def __init__(self):
        # 1. Danh sách Opcode CORE đã gộp nhóm (Giảm từ 141 -> ~70 chiều)
        # Giúp GNN không bị loãng bởi các lệnh bổ trợ
        self.CORE_OPCODES = [
            "STOP", "ADD", "MUL", "SUB", "DIV", "SDIV", "MOD", "SMOD", "ADDMOD", "MULMOD", "EXP", "SIGNEXTEND",
            "LT", "GT", "SLT", "SGT", "EQ", "ISZERO", "AND", "OR", "XOR", "NOT", "BYTE", "SHL", "SHR", "SAR",
            "SHA3", "ADDRESS", "BALANCE", "ORIGIN", "CALLER", "CALLVALUE", "CALLDATALOAD", "CALLDATASIZE", "CALLDATACOPY",
            "CODESIZE", "CODECOPY", "GASPRICE", "EXTCODESIZE", "EXTCODECOPY", "RETURNDATASIZE", "RETURNDATACOPY",
            "EXTCODEHASH", "BLOCKHASH", "COINBASE", "TIMESTAMP", "NUMBER", "DIFFICULTY", "GASLIMIT",
            "SELFBALANCE", "POP", "MLOAD", "MSTORE", "MSTORE8", "SLOAD", "SSTORE", "JUMP", "JUMPI",
            "PC", "MSIZE", "GAS", "JUMPDEST", 
            "PUSH_ANY", "DUP_ANY", "SWAP_ANY", # Gộp nhóm để tăng mật độ thông tin
            "LOG0", "LOG1", "LOG2", "LOG3", "LOG4", "CREATE", "CALL", "CALLCODE", "RETURN", "DELEGATECALL",
            "CREATE2", "STATICCALL", "REVERT", "INVALID", "SELFDESTRUCT"
        ]
        # This order is part of the 89-dimensional feature schema.  A set would
        # silently permute these seven dimensions between Python processes.
        self.SECURITY_OPCODES = (
            "CALL", "DELEGATECALL", "STATICCALL", "SSTORE",
            "SELFDESTRUCT", "CREATE", "CREATE2",
        )

    def _extract_features(self, opcodes) -> np.ndarray:
        # Tín hiệu cực quan trọng:
        # Cờ HAS_REVERT giúp GNN phân biệt giữa Arithmetic có check và không check[cite: 1]
        has_revert = 1.0 if any(op.name == "REVERT" for op in opcodes) else 0.0
        
        hist = np.zeros(len(self.CORE_OPCODES))
        for op in opcodes:
            name = op.name
            if name.startswith("PUSH"): target_op = "PUSH_ANY"
            elif name.startswith("DUP"): target_op = "DUP_ANY"
            elif name.startswith("SWAP"): target_op = "SWAP_ANY"
            else: target_op = name

            if target_op in self.CORE_OPCODES:
                hist[self.CORE_OPCODES.index(target_op)] += 1

        # Thay vì để 0.0 vô nghĩa, ta đưa chiều dài block và cờ Revert vào[cite: 1]
        length = np.array([len(opcodes)], dtype=np.float32)
        extra_signals = np.array([has_revert], dtype=np.float32) 
        
        sec_flags = np.array([1.0 if any(op.name == s for op in opcodes) else 0.0 for s in self.SECURITY_OPCODES])

        return np.concatenate([hist, length, extra_signals, sec_flags])

    def build_cfg(self, bytecode_hex: str) -> nx.DiGraph:
        if bytecode_hex.startswith("0x"): bytecode_hex = bytecode_hex[2:]
        try:
            instructions = list(disassemble_all(bytes.fromhex(bytecode_hex)))
        except Exception: return None
        
        blocks = self._identify_basic_blocks(instructions)
        G = self._build_edges(blocks)
        for block_id, block_data in G.nodes(data=True):
            G.nodes[block_id]["features"] = self._extract_features(block_data["opcodes"])
        return G

    def _identify_basic_blocks(self, instructions):
        blocks = {}; current_block = []; current_id = 0
        for inst in instructions:
            if inst.name == "JUMPDEST" and current_block:
                blocks[current_id] = {"opcodes": current_block}
                current_id = inst.pc; current_block = []
            current_block.append(inst)
            if inst.name in ["JUMP", "JUMPI", "STOP", "RETURN", "REVERT", "INVALID", "SELFDESTRUCT"]:
                blocks[current_id] = {"opcodes": current_block}
                current_id = inst.pc + inst.size; current_block = []
        if current_block: blocks[current_id] = {"opcodes": current_block}
        return blocks

    def _build_edges(self, blocks):
        G = nx.DiGraph(); block_ids = sorted(list(blocks.keys()))
        for i, b_id in enumerate(block_ids):
            G.add_node(b_id, opcodes=blocks[b_id]["opcodes"])
            last_op = blocks[b_id]["opcodes"][-1].name
            if last_op not in ["JUMP", "STOP", "RETURN", "REVERT", "INVALID", "SELFDESTRUCT"]:
                if i + 1 < len(block_ids): G.add_edge(b_id, block_ids[i+1])
        return G
