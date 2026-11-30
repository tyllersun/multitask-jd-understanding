"""Precision context-guarded domain lexicon matcher for IC/hardware, non-tech, office, and language skills."""
from __future__ import annotations

import re

from condenser import _EXTRA_NEGATION_RE
from xdata_pipeline.cleaning import body_rules
from xdata_pipeline.cleaning.contracts import normalize

_IC_CTX = (
    r'rtl|verilog|systemverilog|vhdl|asic|fpga|soc|ic\s*design|digital\s+ic|analog\s+ic|'
    r'eda|synopsys|cadence|uvm|netlist|wafer|chip|semiconductor|半導體|晶片|晶圓|積體電路|韌體|硬體'
)
_CAD_CTX = r'cam|autocad|solidworks|creo|catia|revit|3d|2d|製圖|繪圖|機構|機械|建築|室內|加工|cnc'
_CAM_CTX = r'cad|cnc|fanuc|加工|刀具|五軸|銑床|車床'
_LANG_LOCAL_CTX = (
    r'聽說讀寫|聽說|讀寫|溝通|對話|流利|精通|熟悉|中等|略懂|基本|檢定|多益|托福|雅思|能力|'
    r'toeic|toefl|ielts|jlpt|n[1-5]|fluent|fluency|proficien\w*|business\s+level|'
    r'write|listen|speak|reading|speaking|writing|communication'
)
_AGILE_CTX = r'scrum|kanban|sprint|jira|pmp|project|產品|專案|敏捷'
_MES_CTX = r'erp|wms|scada|plc|製造|工廠|產線|生管'

_NEGATIVE_PREFIX_RE = re.compile(
    r'(?:不須|無須|無需|不需|不必|毋須|免具備|非必備|非必要|no\s+need|not\s+required|no\s+prior\s+experience)[^。\n；;,，]{0,20}$',
    re.I,
)

# (alias, canonical_name, skill_category, case_sensitive_surface, context_regex, local_only_context)
DOMAIN_SKILL_SPECS: tuple[tuple[str, str, str, bool, str | None, bool], ...] = (
    # --- IC Design / Semiconductor / Hardware ---
    ('RTL design', 'RTL Design', 'hardware', False, None, False),
    ('SystemVerilog', 'SystemVerilog', 'hardware', False, None, False),
    ('System Verilog', 'SystemVerilog', 'hardware', False, None, False),
    ('Verilog', 'Verilog', 'hardware', False, None, False),
    ('VHDL', 'VHDL', 'hardware', False, None, False),
    ('Design Compiler', 'Design Compiler', 'hardware', False, None, False),
    ('PrimeTime', 'PrimeTime', 'hardware', False, None, False),
    ('SpyGlass', 'SpyGlass', 'hardware', False, None, False),
    ('Calibre', 'Mentor Calibre', 'hardware', True, None, False),
    ('Innovus', 'Cadence Innovus', 'hardware', True, None, False),
    ('Verdi', 'Verdi', 'hardware', True, None, False),
    ('Metrology', 'Metrology', 'hardware', False, None, False),
    ('Lithography', 'Lithography', 'hardware', False, None, False),
    ('Thin Film', 'Thin Film', 'hardware', False, None, False),
    ('Etching', 'Etching', 'hardware', False, _IC_CTX, False),
    ('Diffusion', 'Diffusion', 'hardware', False, _IC_CTX, False),
    ('Synthesis', 'Logic Synthesis', 'hardware', False, _IC_CTX, False),
    ('Verification', 'Design Verification', 'hardware', False, _IC_CTX, False),
    ('Simulation', 'Circuit Simulation', 'hardware', False, _IC_CTX, False),
    ('u-architecture', 'Microarchitecture', 'hardware', False, _IC_CTX, False),
    ('microarchitecture', 'Microarchitecture', 'hardware', False, None, False),
    ('ASIC', 'ASIC', 'hardware', True, None, False),
    ('FPGA', 'FPGA', 'hardware', True, None, False),
    ('RTL', 'RTL', 'hardware', True, _IC_CTX, False),
    ('DFT', 'DFT', 'hardware', True, _IC_CTX, False),
    ('APR', 'APR', 'hardware', True, _IC_CTX, False),
    ('STA', 'Static Timing Analysis', 'hardware', True, _IC_CTX, False),
    ('DRC', 'DRC', 'hardware', True, _IC_CTX, False),
    ('LVS', 'LVS', 'hardware', True, _IC_CTX, False),
    ('UVM', 'UVM', 'hardware', True, _IC_CTX, False),
    ('SoC', 'SoC', 'hardware', True, _IC_CTX, False),
    ('MCU', 'MCU', 'hardware', True, None, False),
    ('RTOS', 'RTOS', 'hardware', True, None, False),
    ('PCBA', 'PCBA', 'hardware', True, None, False),
    ('PCB Layout', 'PCB Layout', 'hardware', False, None, False),
    ('PCB', 'PCB', 'hardware', True, None, False),
    ('CNC', 'CNC', 'hardware', True, None, False),
    ('FANUC', 'FANUC', 'hardware', True, None, False),
    ('Oscilloscopes', 'Oscilloscope', 'hardware', False, None, False),
    ('Oscilloscope', 'Oscilloscope', 'hardware', False, None, False),
    ('HBM', 'HBM', 'hardware', True, None, False),
    ('PCIe', 'PCI Express', 'hardware', False, None, False),
    ('USB', 'USB', 'hardware', True, None, False),
    ('I2C', 'I2C', 'hardware', True, None, False),
    ('SPI', 'SPI', 'hardware', True, _IC_CTX + r'|i2c|uart|mcu|embedded|韌體|嵌入式', False),
    ('UART', 'UART', 'hardware', True, None, False),
    ('CAN Bus', 'CAN Bus', 'hardware', False, None, False),
    ('JTAG', 'JTAG', 'hardware', True, None, False),
    ('DDR', 'DDR', 'hardware', True, _IC_CTX + r'|dram|memory|pcb|layout', False),
    ('SerDes', 'SerDes', 'hardware', False, _IC_CTX, False),
    ('PLL', 'PLL', 'hardware', True, _IC_CTX, False),
    ('PMIC', 'PMIC', 'hardware', True, _IC_CTX, False),
    ('CUDA', 'CUDA', 'data', True, None, False),
    ('Robotics', 'Robotics', 'hardware', False, None, False),
    ('ISP', 'Image Signal Processing', 'hardware', True, _IC_CTX + r'|camera|sensor|image', False),
    ('游標卡尺', '游標卡尺', 'hardware', False, None, False),
    ('堆高機', '堆高機', 'hardware', False, None, False),
    ('示波器', '示波器', 'hardware', False, None, False),
    ('NVMe', 'NVMe', 'hardware', False, None, False),
    ('NAND Flash', 'NAND Flash', 'hardware', False, None, False),
    ('NAND', 'NAND Flash', 'hardware', True, _IC_CTX + r'|flash|ssd|nvme|memory', False),
    ('SSD', 'SSD', 'hardware', True, _IC_CTX + r'|nvme|pcie|nand|sata|storage', False),
    ('PCIe-CV', 'PCIe-CV', 'hardware', False, None, False),
    ('HSPICE', 'HSPICE', 'hardware', False, None, False),
    ('FastSPICE', 'FastSPICE', 'hardware', False, None, False),
    ('SPICE', 'SPICE', 'hardware', True, _IC_CTX + r'|analog|circuit', False),
    ('Verilog-A', 'Verilog-A', 'language', False, None, False),
    ('Verilog-AMS', 'Verilog-AMS', 'language', False, None, False),
    ('Programmable Logic Controller (PLC)', 'PLC', 'hardware', False, None, False),
    ('Programmable Logic Controller', 'PLC', 'hardware', False, None, False),
    ('3D Printing', '3D Printing', 'hardware', False, None, False),
    ('3D列印', '3D Printing', 'hardware', False, None, False),
    ('Assembly Language', 'Assembly Language', 'language', False, None, False),

    # --- Software / Enterprise / Data / Cloud ---
    ('ASP.NET Core MVC', 'ASP.NET Core MVC', 'framework', False, None, False),
    ('Entity Framework Core', 'Entity Framework Core', 'framework', False, None, False),
    ('RESTful APIs', 'RESTful API', 'other', False, None, False),
    ('RESTful API', 'RESTful API', 'other', False, None, False),
    ('REST API', 'RESTful API', 'other', False, None, False),
    ('Clean Code', 'Clean Code', 'other', False, None, False),
    ('Microsoft Hyper-V', 'Microsoft Hyper-V', 'cloud', False, None, False),
    ('Hyper-V', 'Microsoft Hyper-V', 'cloud', False, None, False),
    ('UNIX', 'UNIX', 'devops', True, None, False),
    ('Oracle DB', 'Oracle Database', 'database', False, None, False),
    ('Data Analytics', 'Data Analysis', 'data', False, None, False),
    ('AI/ML', 'AI/ML', 'data', True, None, False),

    # --- CAD / Engineering Design / UI-UX & Media ---
    ('AutoCAD', 'AutoCAD', 'design', False, None, False),
    ('AUTO CAD', 'AutoCAD', 'design', False, None, False),
    ('SolidWorks', 'SolidWorks', 'design', False, None, False),
    ('Creo', 'Creo', 'design', False, None, False),
    ('CATIA', 'CATIA', 'design', False, None, False),
    ('Revit', 'Revit', 'design', False, None, False),
    ('SketchUp', 'SketchUp', 'design', False, None, False),
    ('CAD', 'CAD', 'design', True, _CAD_CTX, False),
    ('CAM', 'CAM', 'hardware', True, _CAM_CTX, False),
    ('UI/UX', 'UI/UX', 'design', True, None, False),
    ('UI Design', 'UI Design', 'design', False, None, False),
    ('UX Design', 'UX Design', 'design', False, None, False),
    ('Wireframe', 'Wireframe', 'design', False, None, False),
    ('Design System', 'Design System', 'design', False, None, False),
    ('Design Thinking', 'Design Thinking', 'design', False, None, False),
    ('Canva', 'Canva', 'design', False, None, False),
    ('Premiere', 'Adobe Premiere Pro', 'design', True, None, False),
    ('After Effects', 'Adobe After Effects', 'design', False, None, False),
    ('Figma', 'Figma', 'design', False, None, False),
    ('RWD', 'RWD', 'design', True, None, False),
    ('平面設計', '平面設計', 'design', False, None, False),
    ('視覺設計', '視覺設計', 'design', False, None, False),
    ('室內設計', '室內設計', 'design', False, None, False),

    # --- Business / Supply Chain / Quality / Finance / Marketing ---
    ('SAP', 'SAP', 'business', True, None, False),
    ('ERP', 'ERP', 'business', True, None, False),
    ('CRM', 'CRM', 'business', True, None, False),
    ('WMS', 'WMS', 'business', True, None, False),
    ('MES', 'MES', 'business', True, _MES_CTX, False),
    ('BOM', 'BOM', 'business', True, None, False),
    ('MRP', 'MRP', 'business', True, None, False),
    ('SOP', 'SOP', 'business', True, None, False),
    ('Six Sigma', 'Six Sigma', 'business', False, None, False),
    ('FMEA', 'FMEA', 'business', True, None, False),
    ('APQP', 'APQP', 'business', True, None, False),
    ('PPAP', 'PPAP', 'business', True, None, False),
    ('8D', '8D Report', 'business', True, r'品質|品管|客訴|異常|fmea|qa|qc|quality|defect', False),
    ('PMP', 'PMP', 'business', True, None, False),
    ('Scrum', 'Scrum', 'business', False, None, False),
    ('Agile', 'Agile', 'business', False, _AGILE_CTX, False),
    ('Lean', 'Lean Manufacturing', 'business', True, r'six\s*sigma|kaizen|5s|精實|製造|製程|品管|改善', False),
    ('ISO 9001', 'ISO 9001', 'business', False, None, False),
    ('IATF 16949', 'IATF 16949', 'business', False, None, False),
    ('Project Management', 'Project Management', 'business', False, None, False),
    ('Stakeholder Management', 'Stakeholder Management', 'business', False, None, False),
    ('Risk Management', 'Risk Management', 'business', False, None, False),
    ('Inventory Management', 'Inventory Management', 'business', False, None, False),
    ('Account Management', 'Account Management', 'business', False, None, False),
    ('Supply Chain Management', 'Supply Chain Management', 'business', False, None, False),
    ('Procurement', 'Procurement', 'business', False, None, False),
    ('Payroll', 'Payroll', 'business', False, None, False),
    ('Negotiation', 'Negotiation', 'soft_skill', False, None, False),
    ('Google Sheets', 'Google Sheets', 'office', False, None, False),
    ('採購管理', '採購管理', 'business', False, None, False),
    ('供應商管理', '供應商管理', 'business', False, None, False),
    ('詢比議價', '詢比議價', 'business', False, None, False),
    ('庫存管理', '庫存管理', 'business', False, None, False),
    ('成本控管', '成本控管', 'business', False, None, False),
    ('客戶關係管理', '客戶關係管理', 'business', False, None, False),
    ('POS系統', 'POS系統', 'business', False, None, False),
    ('GA4', 'Google Analytics 4', 'business', True, None, False),
    ('SEO', 'SEO', 'business', True, None, False),
    ('SEM', 'SEM', 'business', True, None, False),

    # --- Office Productivity ---
    ('PowerPoint', 'Microsoft PowerPoint', 'office', False, None, False),
    ('Power Point', 'Microsoft PowerPoint', 'office', False, None, False),
    ('PPT', 'Microsoft PowerPoint', 'office', True, None, False),
    ('Microsoft Office', 'Microsoft Office', 'office', False, None, False),
    ('MS Office', 'Microsoft Office', 'office', False, None, False),
    ('Google Workspace', 'Google Workspace', 'office', False, None, False),
    ('Microsoft Word', 'Microsoft Word', 'office', False, None, False),
    ('Microsoft Excel', 'Microsoft Excel', 'office', False, None, False),
    ('Microsoft Project', 'Microsoft Project', 'office', False, None, False),
    ('MS Project', 'Microsoft Project', 'office', False, None, False),
    ('Pivot Tables', 'Pivot Tables', 'office', False, None, False),
    ('VLOOKUP', 'VLOOKUP', 'office', False, None, False),
    ('Visio', 'Microsoft Visio', 'office', False, None, False),
    ('VBA', 'VBA', 'language', True, None, False),
    ('Excel', 'Excel', 'office', True, None, False),
    ('Word', 'Microsoft Word', 'office', True, None, False),
    ('Outlook', 'Microsoft Outlook', 'office', True, None, False),
    ('文書處理', '文書處理', 'office', False, None, False),
    ('電腦文書處理', '文書處理', 'office', False, None, False),
    ('簡報製作', '簡報製作', 'office', False, None, False),
    ('樞紐分析', '樞紐分析', 'office', False, None, False),

    # --- Technical & Natural Languages ---
    ('MATLAB', 'MATLAB', 'language', False, None, False),
    ('TCL', 'Tcl', 'language', True, _IC_CTX + r'|script|python|perl|eda', False),
    ('Perl', 'Perl', 'language', False, None, False),
    ('Shell Script', 'Shell Script', 'language', False, None, False),
    ('CMake', 'CMake', 'devops', False, None, False),
    ('TOEIC', 'TOEIC', 'language', True, None, False),
    ('JLPT', 'JLPT', 'language', True, None, False),
    ('tiếng Trung', 'Chinese', 'language', False, None, False),
    ('tiếng Anh', 'English', 'language', False, None, False),
    ('English', 'English', 'language', False, _LANG_LOCAL_CTX, True),
    ('英文', 'English', 'language', False, _LANG_LOCAL_CTX, True),
    ('英語', 'English', 'language', False, _LANG_LOCAL_CTX, True),
    ('Japanese', 'Japanese', 'language', False, _LANG_LOCAL_CTX, True),
    ('日文', 'Japanese', 'language', False, _LANG_LOCAL_CTX, True),
    ('日本語', 'Japanese', 'language', False, _LANG_LOCAL_CTX, True),
    ('Korean', 'Korean', 'language', False, _LANG_LOCAL_CTX, True),
    ('韓文', 'Korean', 'language', False, _LANG_LOCAL_CTX, True),
    ('台語', 'Taiwanese Hokkien', 'language', False, _LANG_LOCAL_CTX, True),

    # --- Security & Networking ---
    ('Information Security', 'Information Security', 'security', False, None, False),
    ('Cybersecurity', 'Cybersecurity', 'security', False, None, False),
    ('Firewall', 'Firewall', 'security', False, None, False),
    ('VPN', 'VPN', 'security', True, None, False),
    ('WAF', 'WAF', 'security', True, None, False),
    ('SIEM', 'SIEM', 'security', True, None, False),
    ('ISO 27001', 'ISO 27001', 'security', False, None, False),
    ('防火牆', 'Firewall', 'security', False, None, False),
    ('資訊安全', 'Information Security', 'security', False, None, False),

    # --- Data / AI ---
    ('System Architecture', 'System Architecture', 'other', False, None, False),
    ('Data Analysis', 'Data Analysis', 'data', False, None, False),
    ('Generative AI', 'Generative AI', 'data', False, None, False),
    ('數據分析', '數據分析', 'data', False, None, False),
    ('資料分析', '數據分析', 'data', False, None, False),

    # --- Soft Skills ---
    ('Communication Skills', 'Communication', 'soft_skill', False, None, False),
    ('Technical Communication', 'Communication', 'soft_skill', False, None, False),
    ('Communication', 'Communication', 'soft_skill', False, None, False),
    ('Cross-Functional Collaboration', 'Cross-Functional Collaboration', 'soft_skill', False, None, False),
    ('Problem Solving', 'Problem Solving', 'soft_skill', False, None, False),
    ('Problem-Solving', 'Problem Solving', 'soft_skill', False, None, False),
    ('Structured Problem-Solving', 'Problem Solving', 'soft_skill', False, None, False),
    ('Analytical Thinking', 'Analytical Thinking', 'soft_skill', False, None, False),
    ('Analytical Skills', 'Analytical Skills', 'soft_skill', False, None, False),
    ('Technical Leadership', 'Leadership', 'soft_skill', False, None, False),
    ('Interpersonal Skills', 'Interpersonal Skills', 'soft_skill', False, None, False),
    ('Mentoring', 'Mentoring', 'soft_skill', False, None, False),
    ('Kommunikationsfähigkeit', 'Communication', 'soft_skill', False, None, False),
    ('Teamfähigkeit', 'Teamwork', 'soft_skill', False, None, False),
    ('Time Management', 'Time Management', 'soft_skill', False, None, False),
    ('Teamwork', 'Teamwork', 'soft_skill', False, None, False),
    ('Leadership', 'Leadership', 'soft_skill', False, None, False),
    ('跨部門溝通協調', '跨部門溝通協調', 'soft_skill', False, None, False),
    ('跨部門溝通', '跨部門溝通', 'soft_skill', False, None, False),
    ('溝通協調能力', '溝通協調', 'soft_skill', False, None, False),
    ('溝通協調', '溝通協調', 'soft_skill', False, None, False),
    ('溝通能力', '溝通能力', 'soft_skill', False, None, False),
    ('團隊合作', '團隊合作', 'soft_skill', False, None, False),
    ('問題解決', '問題解決', 'soft_skill', False, None, False),
    ('抗壓性', '抗壓性', 'soft_skill', False, None, False),
    ('細心度', '細心度', 'soft_skill', False, None, False),
)


def _compile_surface(alias: str, case_sensitive: bool) -> re.Pattern:
    is_ascii = alias.isascii()
    flags = 0 if case_sensitive else re.I
    escaped = re.escape(alias)
    if is_ascii and (alias[0].isalnum() or alias[0] in '+#'):
        left = r'(?<![A-Za-z0-9+#_.-])'
    elif is_ascii:
        left = r'(?<![A-Za-z0-9])'
    else:
        left = r'(?<![\u4e00-\u9fffA-Za-z0-9])'
    if is_ascii and (alias[-1].isalnum() or alias[-1] in '+#'):
        right = r'(?![A-Za-z0-9+#_.-])'
    elif is_ascii:
        right = r'(?![A-Za-z0-9])'
    else:
        right = r'(?![\u4e00-\u9fffA-Za-z0-9])'
    if case_sensitive and alias.isascii() and alias.isalpha() and alias[0].isupper() and not alias.isupper():
        alt = alias.upper()
        return re.compile(rf'{left}(?:{escaped}|{re.escape(alt)}){right}')
    return re.compile(rf'{left}{escaped}{right}', flags)


_COMPILED_SPECS = [
    {
        'alias': alias,
        'norm': normalize(alias),
        'canonical_name': canon,
        'skill_category': cat,
        'surface_re': _compile_surface(alias, cs),
        'context_re': re.compile(rf'(?:{ctx})', re.I) if ctx else None,
        'local_only': local_only,
    }
    for alias, canon, cat, cs, ctx, local_only in sorted(DOMAIN_SKILL_SPECS, key=lambda x: -len(x[0]))
]


def domain_lexicon_entries() -> dict[str, dict]:
    """Return canonical category mappings for lexicon export."""
    return {
        spec['norm']: {'canonical_name': spec['canonical_name'], 'skill_category': spec['skill_category']}
        for spec in _COMPILED_SPECS
        if spec['norm']
    }


def extract_domain_skills(raw_body: str, segments: list, company_name: str | None = None) -> list[dict]:
    """Extract high-precision context-guarded skills inside condensed body segments."""
    if not raw_body or not segments:
        return []
    body_segs = [seg for seg in segments if getattr(seg, 'raw_start', -1) >= 0]
    if not body_segs:
        return []

    found: list[dict] = []
    occupied: list[tuple[int, int]] = []
    seen_keys: set[tuple[str, str]] = set()
    seg_cache = [
        (seg, raw_body[seg.raw_start:seg.raw_end])
        for seg in body_segs
    ]
    seg_cache = [
        (seg, txt, body_rules.assertion(txt, default=seg.clause_assertion))
        for seg, txt in seg_cache
        if not body_rules.NEGATION.search(txt) and not _EXTRA_NEGATION_RE.search(txt)
    ]
    if not seg_cache:
        return []
    body_text_for_global_ctx = '\n'.join(txt for _, txt, _ in seg_cache)
    body_text_lower = body_text_for_global_ctx.lower()

    for spec in _COMPILED_SPECS:
        ctx_re = spec['context_re']
        if ctx_re is not None and not spec['local_only']:
            if not ctx_re.search(body_text_for_global_ctx):
                continue
        alias_low = spec['alias'].lower()
        if alias_low not in body_text_lower:
            continue

        surf_re = spec['surface_re']
        cat = spec['skill_category']
        for seg, seg_txt, inferred_assert in seg_cache:
            if alias_low not in seg_txt.lower() or inferred_assert == 'negated':
                continue
            for m in surf_re.finditer(seg_txt):
                ms, me = m.span()
                rs = seg.raw_start + ms
                re_i = seg.raw_start + me
                if any(not (re_i <= os_i or rs >= oe_i) for os_i, oe_i in occupied):
                    continue
                if _NEGATIVE_PREFIX_RE.search(seg_txt[:ms]):
                    continue
                if ctx_re is not None and spec['local_only']:
                    win_s = max(0, ms - 36)
                    win_e = min(len(seg_txt), me + 36)
                    local_window = seg_txt[win_s:ms] + ' ' + seg_txt[me:win_e]
                    if not ctx_re.search(local_window):
                        continue
                term = raw_body[rs:re_i]
                if body_rules.NON_SKILL.match(term) or body_rules.CONTACT.search(term):
                    continue
                key = (normalize(term), inferred_assert)
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                occupied.append((rs, re_i))
                found.append({
                    'term': term,
                    'skill_category': cat,
                    'assertion': inferred_assert,
                    'start': rs,
                    'end': re_i,
                    'confidence': 0.98,
                })
                break
    return found
