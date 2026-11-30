"""V8 Expanded Role Taxonomy (job-role-v4: 16 L1 / 81 L2) & Clean 17-Category Skill Schema."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import sys

_SRC_DIR = Path(__file__).resolve().parent
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from paths import resolve_model_root, resolve_pipelines_root

ROOT = resolve_model_root(__file__)
PIPELINES_ROOT = resolve_pipelines_root(ROOT)
if str(PIPELINES_ROOT) not in sys.path:
    sys.path.insert(0, str(PIPELINES_ROOT))

from xdata_pipeline.cleaning import role_classification

DATA_DIR = ROOT / 'data'
BASE_TAXONOMY_JSON = PIPELINES_ROOT / 'config/job-role-taxonomy.json'

# Clean 17-category Skill Schema (replaces ambiguous 'language' with programming_language + natural_language,
# and adds 3 high-volume non-tech professional domains to drain the 'other' black hole).
SKILL_CATEGORIES_V8 = (
    'business',
    'cloud',
    'construction_mep',
    'data',
    'database',
    'design',
    'devops',
    'finance_legal',
    'framework',
    'hardware',
    'healthcare_clinical',
    'natural_language',
    'office',
    'other',
    'programming_language',
    'security',
    'soft_skill',
)
SKILL_CAT_V8_TO_IDX = {c: i for i, c in enumerate(SKILL_CATEGORIES_V8)}

# Deterministic migration helpers for unambiguous terms when converting v1-v7 'language' -> v8
NATURAL_LANGUAGE_TERMS = frozenset({
    'english', 'chinese', 'mandarin', 'japanese', 'korean', 'spanish', 'french', 'german',
    'vietnamese', 'thai', 'indonesian', 'taiwanese', 'cantonese', 'arabic', 'russian',
    'italian', 'portuguese', 'dutch', 'malay', 'tagalog', 'hindi', 'toeic', 'toefl', 'ielts',
    'jlpt', 'n1', 'n2', 'n3', 'topik', 'gept', '英文', '英語', '中文', '國語', '台語', '閩南語',
    '客語', '日文', '日語', '韓文', '韓語', '德文', '法文', '西班牙文', '越南文', '泰文', '印尼文',
    '粵語', '廣東話', '多益', '托福', '雅思', '日檢', '中英文', '雙語', '外語', '英文能力', '英語能力',
    '英文聽說讀寫', '英文溝通', '日文能力', '韓文能力', 'bilingual', 'multilingual',
    'fluent english', 'business english', 'english proficiency', 'english communication',
})

PROGRAMMING_LANGUAGE_TERMS = frozenset({
    'python', 'java', 'c', 'c++', 'c#', 'javascript', 'typescript', 'go', 'golang', 'rust',
    'php', 'ruby', 'swift', 'kotlin', 'scala', 'r', 'matlab', 'perl', 'shell', 'bash',
    'powershell', 'vba', 'vb.net', 'vb', 'delphi', 'objective-c', 'dart', 'elixir', 'erlang',
    'haskell', 'lua', 'groovy', 'fortran', 'cobol', 'assembly', 'verilog', 'systemverilog',
    'vhdl', 'tcl', 'html', 'html5', 'css', 'css3', 'sass', 'scss', 'less', 'solidity', 'julia',
    'abap', 'apex', 'pl/sql', 't-sql', 'graphql', 'xml', 'json', 'yaml', 'zig', 'ocaml',
    'r language', 'c/c++', 'js', 'ts', 'py', 'node.js', 'nodejs',
})

NEW_FAMILIES_V4: dict[str, dict] = {
    'construction_mep_ehs': {
        'label': '營造、建築與環安衛',
        'roles': {
            'civil_construction_engineer': {
                'titles': ['土木工程師', '營造工程師', '工地主任', '工地監工', '現場監工', '結構工程師', '大地工程師', '測量工程師', '工務工程師'],
                'cues': ['營造工程', '工地監工', '工程估價', '建照申請', '結構設計', '土木施工'],
                'retrieval_terms': ['工程進度控管', '現場施工查驗', '估驗計價', '發包監造', '建築施工圖', 'civil engineering', 'construction supervision', 'site engineer'],
                'decision_description': 'Civil, structural, or construction site engineering, supervision, surveying, and quantity estimation',
            },
            'architect_interior_designer': {
                'titles': ['建築師', '建築設計師', '室內設計師', '空間設計師', '室內設計助理', '景觀設計師'],
                'cues': ['室內設計', '商業空間設計', '建築設計', '空間規劃', '裝修設計'],
                'retrieval_terms': ['施工圖繪製', '丈量放樣', '3d 渲染提案', '建材挑選', 'interior design', 'architectural design', 'autocad sketchup'],
                'decision_description': 'Architectural, interior, commercial space, or landscape design and drafting',
            },
            'mep_electrical_technician': {
                'titles': ['水電工程師', '水電技師', '水電師傅', '機電工程師', '空調工程師', '空調技師', '冷凍空調技師', '消防工程師', '弱電工程師'],
                'cues': ['水電工程', '機電工程', '冷凍空調', '消防設備檢修', '弱電系統', '高低壓配電'],
                'retrieval_terms': ['管線配置施工', '空調冷氣安裝維修', '弱電監控佈線', '消防申報檢修', 'mep engineering', 'hvac technician', 'electrical installation'],
                'decision_description': 'Building electrical, plumbing, HVAC, fire protection, or low-voltage MEP installation and maintenance',
            },
            'ehs_safety_specialist': {
                'titles': ['職安工程師', '工安工程師', '環安衛工程師', '職業安全衛生管理員', '勞安管理員', '工安管理師', '環安工程師'],
                'cues': ['職業安全衛生', '環安衛', '工安稽核', 'iso 45001', '廢棄物清運', '勞安'],
                'retrieval_terms': ['現場安全巡檢', '危害辨識與風險評估', '消防與職災預防', '環保法規申報', 'ehs', 'occupational safety', 'environmental health safety'],
                'decision_description': 'Occupational health, workplace safety, industrial hygiene, and environmental compliance (EHS)',
            },
            'automotive_maintenance_technician': {
                'titles': ['汽車維修技師', '汽修技師', '機車維修技師', '車輛維修員', '鈑金技師', '噴漆技師', '設備維修技師'],
                'cues': ['汽車維修', '車輛保養', '引擎檢修', '底盤維修', '機車維修', '鈑金噴漆'],
                'retrieval_terms': ['故障診斷與修護', '輪胎定位更換', '定期保養檢修', 'automotive technician', 'vehicle mechanic', 'repair maintenance'],
                'decision_description': 'Diagnose, repair, and service automobiles, motorcycles, heavy vehicles, or mechanical equipment',
            },
        },
    },
    'facility_security_transport': {
        'label': '物業、保全、清潔與運輸',
        'roles': {
            'security_guard': {
                'titles': ['保全人員', '保全員', '夜班保全', '日班保全', '警衛', '駐衛警', '安全管制員'],
                'cues': ['門禁管制', '廠區巡邏', '社區保全', '安全維護', '訪客登記'],
                'retrieval_terms': ['監控室值勤', '車道指揮管制', '夜間巡檢打卡', '包裹信件收發', 'security guard', 'access control', 'patrol'],
                'decision_description': 'Site security, access control, patrol, CCTV monitoring, and safety guard duties',
            },
            'cleaner_housekeeper': {
                'titles': ['清潔人員', '清潔員', '房務人員', '房務員', '飯店房務', '環境維護員', '洗碗人員', '家事服務員'],
                'cues': ['環境清潔', '客房清潔', '公共區域打掃', '垃圾分類清運', '房務整理'],
                'retrieval_terms': ['床單備品更換', '地板廁所清潔', '居家清潔打掃', 'housekeeping', 'janitor', 'cleaner', 'sanitation'],
                'decision_description': 'Commercial, residential, or hotel housekeeping, cleaning, sanitation, and room preparation',
            },
            'driver_delivery': {
                'titles': ['職業司機', '貨車司機', '大貨車司機', '聯結車司機', '外送員', '配送司機', '快遞員', '公車司機', '公務車司機'],
                'cues': ['貨物配送', '駕駛車輛', '外送服務', '聯結車駕駛', '大客車駕駛'],
                'retrieval_terms': ['職業駕照', '裝卸貨配送', '路線送貨簽收', '車輛日常檢查', 'delivery driver', 'truck driver', 'courier'],
                'decision_description': 'Operate delivery vans, trucks, buses, or passenger vehicles to transport goods or passengers',
            },
            'property_management': {
                'titles': ['物業管理師', '物業經理', '社區總幹事', '社區經理', '大樓管理員', '社區秘書', '駐點主任'],
                'cues': ['社區管理', '管委會', '物業管理', '公設維護管理', '大樓行政'],
                'retrieval_terms': ['管理費收繳催收', '召開區分所有權人會議', '住戶意見處理', '廠商修繕協調', 'property management', 'building manager', 'community management'],
                'decision_description': 'Manage residential or commercial properties, HOA meetings, building operations, and tenant relations',
            },
        },
    },
    'media_creative_content': {
        'label': '影視、媒體與文字創作',
        'roles': {
            'video_photo_producer': {
                'titles': ['攝影師', '影音剪輯師', '影片製作人員', '剪輯師', '動態設計師', '燈光師', '錄影師', '後製人員', '3d 動畫師'],
                'cues': ['影片剪輯', '動態攝影', '影音後製', '平面攝影', '商業攝影', '短影音製作'],
                'retrieval_terms': ['premiere', 'after effects', '達文西調色', '腳本分鏡拍攝', 'video editing', 'videographer', 'photographer', 'post-production'],
                'decision_description': 'Photography, videography, film production, video editing, motion graphics, and 3D animation',
            },
            'content_editor_translator': {
                'titles': ['文字編輯', '主編', '記者', '文案企劃', '翻譯人員', '口譯員', '英譯中翻譯', '日文翻譯', '採訪編輯'],
                'cues': ['文章撰寫', '新聞採訪', '書籍編輯', '中英翻譯', '口譯翻譯', '文案撰寫'],
                'retrieval_terms': ['稿件審校潤飾', '專題採訪報導', '多語本地化翻譯', 'copywriting', 'journalist', 'editor', 'translator', 'interpreter'],
                'decision_description': 'Editorial writing, journalism, copywriting, proofreading, translation, and interpretation',
            },
            'host_performer_creator': {
                'titles': ['直播主', '網路主播', '活動主持人', '影音創作者', '內容創作者', '演員', '模特兒', '配音員'],
                'cues': ['直播帶貨', '直播互動', '舞台主持', '演出表演', '短影音出鏡'],
                'retrieval_terms': ['鏡頭前互動', '產品開箱介紹', '粉絲經營互動', 'live host', 'livestreamer', 'content creator', 'performer'],
                'decision_description': 'Livestream hosting, on-camera content creation, event hosting, acting, or live performance',
            },
        },
    },
    'wellness_personal_service': {
        'label': '美容、健身與生活服務',
        'roles': {
            'beauty_hair_specialist': {
                'titles': ['美容師', '美髮師', '髮型設計師', '美甲師', '美睫師', '芳療師', '按摩師', '彩妝師', '新娘秘書', '醫美諮詢師'],
                'cues': ['美髮造型', '臉部保養', '美甲美睫', '精油芳療', '經絡按摩', '剪燙染護'],
                'retrieval_terms': ['肌膚護理療程', '頭皮膚質護理', '客製化造型服務', 'beautician', 'hairstylist', 'esthetician', 'massage therapist'],
                'decision_description': 'Hair styling, skincare, aesthetics, nails, lashes, makeup, spa therapy, or massage services',
            },
            'fitness_sports_coach': {
                'titles': ['健身教練', '私人教練', '皮拉提斯老師', '瑜珈老師', '游泳教練', '救生員', '運動教練', '體適能教練'],
                'cues': ['一對一健身教學', '皮拉提斯教學', '瑜珈課程', '泳池救生', '肌力體能訓練'],
                'retrieval_terms': ['體態評估與課表規劃', '團課指導', '水域安全維護', 'personal trainer', 'fitness coach', 'pilates', 'lifeguard'],
                'decision_description': 'Personal training, fitness/yoga/pilates coaching, sports instruction, or certified lifeguarding',
            },
            'pet_groomer_vet': {
                'titles': ['獸醫師', '獸醫助理', '寵物美容師', '寵物照護員', '動物醫院助理'],
                'cues': ['寵物美容', '動物診療', '毛孩照護', '犬貓洗澡剪毛', '獸醫臨床'],
                'retrieval_terms': ['寵物住宿照顧', '協助動物醫療保定', '犬貓造型修剪', 'veterinarian', 'pet groomer', 'animal care'],
                'decision_description': 'Veterinary clinical care, vet assisting, pet grooming, or animal shelter/boarding care',
            },
        },
    },
}

EXTRA_ROLES_IN_EXISTING_FAMILIES_V4: dict[str, dict[str, dict]] = {
    'corporate': {
        'financial_services_broker': {
            'titles': ['理財專員', '銀行行員', '證券營業員', '保險業務員', '核保理賠專員', '不動產經紀人', '房仲專員', '代銷人員', '金融交易員', '授信徵信專員'],
            'cues': ['金融商品銷售', '銀行存匯', '證券經紀', '保險核保理賠', '房屋仲介', '不動產買賣租賃'],
            'retrieval_terms': ['財富管理資產配置', '基金債券信託', '帶看議價簽約', '放款徵審作業', 'wealth management', 'real estate agent', 'insurance underwriting', 'securities broker'],
            'decision_description': 'Banking, wealth management, securities brokerage, insurance underwriting/claims, or real estate brokerage',
        },
        'patent_ip_specialist': {
            'titles': ['專利工程師', '專利師', '智財工程師', '智財專員', '商標專員'],
            'cues': ['專利說明書撰寫', '專利檢索分析', '專利迴避設計', '智慧財產權申請', '商標申請'],
            'retrieval_terms': ['答辯審查意見', '專利侵權分析', '各國專利申請流程', 'patent engineer', 'intellectual property', 'patent prosecution'],
            'decision_description': 'Patent drafting, prior-art search, patent prosecution, IP portfolio management, and trademark filing',
        },
    },
    'healthcare': {
        'social_worker_counselor': {
            'titles': ['社工師', '社會工作師', '社工員', '諮商心理師', '臨床心理師', '教保員', '托育人員', '保母', '幼教老師'],
            'cues': ['個案輔導', '社會福利資源連結', '心理諮商', '幼兒托育照護', '教保服務'],
            'retrieval_terms': ['家訪評估與處遇計畫', '社區團體活動帶領', '嬰幼兒生活照顧', 'social worker', 'counselor', 'psychologist', 'early childhood care'],
            'decision_description': 'Licensed social work, case management, psychological counseling, or early childhood care/preschool education',
        },
    },
}

# Tighten existing near-miss role aliases/cues/descriptions so Gemini & rules stop dropping them to unknown
EXISTING_ROLE_PATCHES_V4: dict[str, dict] = {
    'ml_engineer': {
        'add_titles': ['ai 工程師', 'ai engineer', 'llm engineer', '演算法工程師'],
        'add_cues': ['ai 應用開發', 'llm 開發', '生成式 ai'],
    },
    'finance_accounting': {
        'add_titles': ['fp&a', '財務分析師', '稅務專員', '出納專員', '稽核專員', '股務專員'],
        'add_cues': ['預算編列分析', 'fp&a', '內部稽核', '股務作業'],
    },
    'care_worker': {
        'add_titles': ['居服員', '照服員', '居家服務員', '長照居服員'],
        'add_cues': ['居服員', '居家長照', 'aa碼'],
    },
    'process_engineer': {
        'add_titles': ['生產工程師', '製造工程師', 'ie 工程師', '工業工程師'],
        'add_cues': ['生產製程', '工業工程', '產能提升'],
    },
    'cook': {
        'add_titles': ['甜點師', '烘焙師', '麵包師傅', '西點師傅', '料理長', '主廚', '內場人員'],
        'add_cues': ['西點烘焙', '甜點製作', '麵包製作'],
    },
    'retail_associate': {
        'add_titles': ['加油員', '加油站人員', '收銀員', '專櫃人員'],
        'add_cues': ['加油站服務', '專櫃銷售'],
    },
}


def build_job_role_v4_taxonomy(base_data: dict | None = None) -> dict:
    data = copy.deepcopy(base_data if base_data is not None else json.loads(BASE_TAXONOMY_JSON.read_text(encoding='utf-8')))
    data['version'] = 'job-role-v4'
    families = data['families']

    # Apply patches to existing roles
    for fam_obj in families.values():
        roles = fam_obj['roles']
        for role_id, patch in EXISTING_ROLE_PATCHES_V4.items():
            if role_id not in roles:
                continue
            r = roles[role_id]
            for t in patch.get('add_titles', ()):
                if t not in r['titles']:
                    r['titles'].append(t)
            for c in patch.get('add_cues', ()):
                if c not in r['cues']:
                    r['cues'].append(c)

    # Add new roles inside existing families
    for fam_id, extra_roles in EXTRA_ROLES_IN_EXISTING_FAMILIES_V4.items():
        for role_id, spec in extra_roles.items():
            families[fam_id]['roles'][role_id] = copy.deepcopy(spec)

    # Add new L1 families
    for fam_id, fam_spec in NEW_FAMILIES_V4.items():
        families[fam_id] = copy.deepcopy(fam_spec)

    return data


def write_v4_draft_files(out_dir: Path = DATA_DIR) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    v4_data = build_job_role_v4_taxonomy()
    json_path = out_dir / 'job-role-taxonomy-v4.json'
    csv_path = out_dir / 'job_role_taxonomy_v4.csv'
    json_path.write_text(json.dumps(v4_data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    idx = role_classification.build_taxonomy(v4_data)
    csv_path.write_text(role_classification.seed_csv(idx), encoding='utf-8')
    n_l1 = len(v4_data['families'])
    n_l2 = sum(len(f['roles']) for f in v4_data['families'].values())
    print(f'[V4Taxonomy] Built {idx.version} (L1={n_l1}, L2={n_l2}, aliases={len(idx.titles)}, fp={idx.fingerprint[:12]}) -> {json_path.name}, {csv_path.name}')
    return json_path, csv_path


if __name__ == '__main__':
    write_v4_draft_files()
