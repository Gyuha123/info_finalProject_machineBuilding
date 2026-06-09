import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os, warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, roc_auc_score,
                             confusion_matrix, roc_curve, classification_report)

# ── 페이지 설정 ──────────────────────────────────────────────
st.set_page_config(
    page_title="PhishGuard — 스팸 탐지 분석기",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── 전역 CSS ─────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
    background-color: #0D1117;
    color: #E6EDF3;
}
[data-testid="stSidebar"] {
    background-color: #161B22;
    border-right: 1px solid #21262D;
}
[data-testid="stSidebar"] * { color: #E6EDF3 !important; }
[data-testid="stAppViewContainer"] > .main { background-color: #0D1117; }
[data-testid="block-container"] { padding-top: 2rem; }

.pg-card {
    background: #161B22;
    border: 1px solid #21262D;
    border-radius: 12px;
    padding: 24px 28px;
    margin-bottom: 16px;
}
.pg-card-accent {
    background: linear-gradient(135deg, #161B22 0%, #0D2137 100%);
    border: 1px solid #00D4AA33;
    border-radius: 12px;
    padding: 24px 28px;
    margin-bottom: 16px;
}
.pg-hero {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 2.4rem;
    font-weight: 500;
    letter-spacing: -0.02em;
    color: #E6EDF3;
    line-height: 1.2;
}
.pg-hero span { color: #00D4AA; }
.pg-sub { font-size: 0.95rem; color: #8B949E; margin-top: 6px; font-weight: 300; }
.pg-label {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.7rem;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: #8B949E;
    margin-bottom: 4px;
}
.pg-value {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 2rem;
    font-weight: 500;
    color: #E6EDF3;
}
.pg-value-sm {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 1.1rem;
    font-weight: 500;
    color: #E6EDF3;
}
.gauge-bar-bg {
    width: 100%;
    height: 10px;
    background: #21262D;
    border-radius: 99px;
    overflow: hidden;
    margin: 10px 0 6px;
}
.badge-safe {
    display: inline-block;
    background: #00D4AA18; color: #00D4AA;
    border: 1px solid #00D4AA44;
    border-radius: 6px; padding: 4px 12px;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.8rem; font-weight: 500;
}
.badge-danger {
    display: inline-block;
    background: #FF4B6E18; color: #FF4B6E;
    border: 1px solid #FF4B6E44;
    border-radius: 6px; padding: 4px 12px;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.8rem; font-weight: 500;
}
.badge-warn {
    display: inline-block;
    background: #FFA50018; color: #FFA500;
    border: 1px solid #FFA50044;
    border-radius: 6px; padding: 4px 12px;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.8rem; font-weight: 500;
}
.pg-divider { border: none; border-top: 1px solid #21262D; margin: 20px 0; }
[data-baseweb="tab-list"] { background: #161B22 !important; border-bottom: 1px solid #21262D !important; }
[data-baseweb="tab"] { color: #8B949E !important; font-size: 0.85rem !important; padding: 10px 20px !important; }
[aria-selected="true"][data-baseweb="tab"] { color: #00D4AA !important; border-bottom: 2px solid #00D4AA !important; background: transparent !important; }
[data-testid="stSlider"] > div > div > div > div { background: #00D4AA !important; }
[data-testid="baseButton-primary"] {
    background: #00D4AA !important; color: #0D1117 !important;
    border: none !important; font-weight: 600 !important;
    border-radius: 8px !important;
}
</style>
""", unsafe_allow_html=True)

# ── 컬럼 정의 ─────────────────────────────────────────────────
WORD_FEATURES = [
    'word_freq_make','word_freq_address','word_freq_all','word_freq_3d',
    'word_freq_our','word_freq_over','word_freq_remove','word_freq_internet',
    'word_freq_order','word_freq_mail','word_freq_receive','word_freq_will',
    'word_freq_people','word_freq_report','word_freq_addresses','word_freq_free',
    'word_freq_business','word_freq_email','word_freq_you','word_freq_credit',
    'word_freq_your','word_freq_font','word_freq_000','word_freq_money',
    'word_freq_hp','word_freq_hpl','word_freq_george','word_freq_650',
    'word_freq_lab','word_freq_labs','word_freq_telnet','word_freq_857',
    'word_freq_data','word_freq_415','word_freq_85','word_freq_technology',
    'word_freq_1999','word_freq_parts','word_freq_pm','word_freq_direct',
    'word_freq_cs','word_freq_meeting','word_freq_original','word_freq_project',
    'word_freq_re','word_freq_edu','word_freq_table','word_freq_conference'
]
CHAR_FEATURES = ['char_freq_;','char_freq_(','char_freq_[','char_freq_!','char_freq_$','char_freq_#']
CAP_FEATURES  = ['capital_run_length_average','capital_run_length_longest','capital_run_length_total']
ALL_FEATURES  = WORD_FEATURES + CHAR_FEATURES + CAP_FEATURES
TARGET        = 'spam'

# ── 데이터 & 모델 (캐시) ──────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_and_train():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    df = pd.read_csv(os.path.join(base_dir, 'spambase.csv'))

    col = 'capital_run_length_total'
    Q1, Q3 = df[col].quantile(0.25), df[col].quantile(0.75)
    df = df[(df[col] >= Q1 - 1.5*(Q3-Q1)) & (df[col] <= Q3 + 1.5*(Q3-Q1))].copy()

    X, y = df[ALL_FEATURES], df[TARGET]
    scaler  = StandardScaler()
    X_sc    = pd.DataFrame(scaler.fit_transform(X), columns=ALL_FEATURES)

    X_tr, X_te, y_tr, y_te = train_test_split(
        X_sc, y, test_size=0.2, random_state=42, stratify=y)

    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X_tr, y_tr)

    y_pred = model.predict(X_te)
    y_prob = model.predict_proba(X_te)[:,1]
    fpr, tpr, _ = roc_curve(y_te, y_prob)

    metrics = {
        'accuracy': accuracy_score(y_te, y_pred),
        'auc'     : roc_auc_score(y_te, y_prob),
        'cm'      : confusion_matrix(y_te, y_pred),
        'fpr': fpr, 'tpr': tpr,
        'report'  : classification_report(y_te, y_pred,
                        target_names=['정상','스팸'], output_dict=True),
    }
    coef = pd.Series(model.coef_[0], index=ALL_FEATURES)
    return df, model, scaler, metrics, coef

with st.spinner("모델 학습 중…"):
    df, model, scaler, metrics, coef = load_and_train()

spam_df = df[df[TARGET] == 1]
ham_df  = df[df[TARGET] == 0]

# ══════════════════════════════════════════════════════════════
# 사이드바
# ══════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("""
    <div style='padding:4px 0 20px'>
      <div style='font-family:IBM Plex Mono,monospace;font-size:1.1rem;
                  color:#00D4AA;font-weight:500;letter-spacing:.05em;'>
        🛡️ PhishGuard
      </div>
      <div style='font-size:.75rem;color:#8B949E;margin-top:4px;'>
        피싱·스팸 탐지 분석기 v1.0
      </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<div class='pg-label'>데이터셋</div>", unsafe_allow_html=True)
    st.markdown(f"<div class='pg-value-sm'>{len(df):,}건</div>", unsafe_allow_html=True)
    st.markdown("<div class='pg-sub' style='font-size:.75rem;'>UCI Spambase · HP 연구소</div>",
                unsafe_allow_html=True)
    st.markdown("<hr class='pg-divider'>", unsafe_allow_html=True)

    st.markdown("<div class='pg-label'>모델 정확도</div>", unsafe_allow_html=True)
    st.markdown(f"<div class='pg-value' style='color:#00D4AA'>{metrics['accuracy']*100:.2f}%</div>",
                unsafe_allow_html=True)
    st.markdown("<div class='pg-label' style='margin-top:14px;'>AUC-ROC</div>",
                unsafe_allow_html=True)
    st.markdown(f"<div class='pg-value' style='color:#00D4AA'>{metrics['auc']:.4f}</div>",
                unsafe_allow_html=True)
    st.markdown("<hr class='pg-divider'>", unsafe_allow_html=True)

    st.markdown("<div class='pg-label'>탐색 메뉴</div>", unsafe_allow_html=True)
    page = st.radio("", ["🔍 이메일 분석", "📊 모델 성능", "🔬 데이터 탐색"],
                    label_visibility="collapsed")

# ══════════════════════════════════════════════════════════════
# 헤더
# ══════════════════════════════════════════════════════════════
st.markdown("""
<div class='pg-card-accent'>
  <div class='pg-hero'>Phish<span>Guard</span></div>
  <div class='pg-sub'>
    UCI Spambase 실데이터 기반 로지스틱 회귀 모델 —
    이메일의 언어적·구조적 특징으로 피싱·스팸을 실시간 탐지합니다
  </div>
</div>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════
# 페이지 1 — 이메일 분석
# ══════════════════════════════════════════════════════════════
if page == "🔍 이메일 분석":

    st.markdown("### 이메일 특징 입력")
    st.markdown("<div class='pg-sub' style='margin-bottom:20px;'>슬라이더를 조절하면 실시간으로 스팸 확률이 계산됩니다.</div>",
                unsafe_allow_html=True)

    col1, col2 = st.columns(2, gap="large")
    with col1:
        st.markdown("<div class='pg-card'>", unsafe_allow_html=True)
        st.markdown("<div class='pg-label'>단어 빈도 (%)</div>", unsafe_allow_html=True)
        w_free    = st.slider("free  (무료 제공 유도)",  0.0, 5.0, 0.0, 0.1)
        w_money   = st.slider("money  (금전 언급)",      0.0, 5.0, 0.0, 0.1)
        w_credit  = st.slider("credit  (신용/결제)",     0.0, 5.0, 0.0, 0.1)
        w_remove  = st.slider("remove  (수신거부 유도)", 0.0, 5.0, 0.0, 0.1)
        w_you     = st.slider("you  (직접 지칭)",        0.0, 5.0, 0.0, 0.1)
        w_your    = st.slider("your  (소유격 강조)",     0.0, 5.0, 0.0, 0.1)
        st.markdown("</div>", unsafe_allow_html=True)

    with col2:
        st.markdown("<div class='pg-card'>", unsafe_allow_html=True)
        st.markdown("<div class='pg-label'>특수문자 & 구조 특징</div>", unsafe_allow_html=True)
        c_exclaim = st.slider("느낌표 ! 빈도 (%)",     0.0, 5.0, 0.0, 0.1)
        c_dollar  = st.slider("달러 $ 기호 빈도 (%)",  0.0, 5.0, 0.0, 0.1)
        cap_avg   = st.slider("대문자 평균 연속 길이",  1.0,15.0, 1.5, 0.5)
        cap_long  = st.slider("대문자 최대 연속 길이",  1.0,50.0, 2.0, 1.0)
        st.markdown("<div class='pg-label' style='margin-top:16px;'>정상 이메일 특징</div>",
                    unsafe_allow_html=True)
        w_hp      = st.slider("hp  (사내 도메인/브랜드)", 0.0, 3.0, 0.0, 0.1)
        w_meeting = st.slider("meeting  (업무 단어)",     0.0, 3.0, 0.0, 0.1)
        st.markdown("</div>", unsafe_allow_html=True)

    # 예측
    inp = {c: 0.0 for c in ALL_FEATURES}
    inp['word_freq_free']             = w_free
    inp['word_freq_money']            = w_money
    inp['word_freq_credit']           = w_credit
    inp['word_freq_remove']           = w_remove
    inp['word_freq_you']              = w_you
    inp['word_freq_your']             = w_your
    inp['char_freq_!']                = c_exclaim
    inp['char_freq_$']                = c_dollar
    inp['capital_run_length_average'] = cap_avg
    inp['capital_run_length_longest'] = cap_long
    inp['word_freq_hp']               = w_hp
    inp['word_freq_meeting']          = w_meeting

    X_in    = pd.DataFrame([inp])
    X_in_sc = scaler.transform(X_in)
    prob    = model.predict_proba(X_in_sc)[0][1]
    pct     = prob * 100

    if pct < 30:
        bar_color = "#00D4AA"
        badge_html = "<span class='badge-safe'>✓ 정상 메일</span>"
        verdict    = "정상 메일로 판별되었습니다"
    elif pct < 60:
        bar_color = "#FFA500"
        badge_html = "<span class='badge-warn'>⚠ 주의 필요</span>"
        verdict    = "일부 스팸 특징이 감지되었습니다"
    else:
        bar_color = "#FF4B6E"
        badge_html = "<span class='badge-danger'>✕ 스팸 의심</span>"
        verdict    = "높은 확률로 스팸·피싱 메일입니다"

    st.markdown(f"""
    <div class='pg-card-accent' style='margin-top:8px;'>
      <div style='display:flex;align-items:center;justify-content:space-between;'>
        <div>
          <div class='pg-label'>스팸 확률 (실시간)</div>
          <div style='font-family:IBM Plex Mono,monospace;font-size:3rem;
                      font-weight:500;color:{bar_color};line-height:1.1;'>
            {pct:.1f}%
          </div>
          <div style='font-size:.85rem;color:#8B949E;margin-top:4px;'>{verdict}</div>
        </div>
        <div style='text-align:right;'>{badge_html}</div>
      </div>
      <div class='gauge-bar-bg'>
        <div style='width:{pct:.1f}%;height:100%;border-radius:99px;background:{bar_color};'></div>
      </div>
      <div style='display:flex;justify-content:space-between;
                  font-family:IBM Plex Mono,monospace;font-size:.7rem;color:#8B949E;'>
        <span>0%</span><span>50%</span><span>100%</span>
      </div>
    </div>
    """, unsafe_allow_html=True)

    # 기여 피처 Top5
    contrib = pd.Series(
        model.coef_[0] * X_in_sc[0], index=ALL_FEATURES
    ).abs().nlargest(5)

    st.markdown("#### 판별에 가장 영향을 준 특징 Top 5")
    fig, ax = plt.subplots(figsize=(8, 2.8), facecolor='#161B22')
    ax.set_facecolor('#161B22')
    short = [n.replace('word_freq_','').replace('char_freq_','')
              .replace('capital_run_length_','cap_') for n in contrib.index]
    ax.barh(short[::-1], contrib.values[::-1], color=bar_color, alpha=0.85)
    ax.tick_params(colors='#8B949E', labelsize=10)
    ax.spines[:].set_color('#21262D')
    ax.set_xlabel("기여도 (절댓값)", color='#8B949E', fontsize=9)
    plt.tight_layout(pad=1.2)
    st.pyplot(fig)
    plt.close()

# ══════════════════════════════════════════════════════════════
# 페이지 2 — 모델 성능
# ══════════════════════════════════════════════════════════════
elif page == "📊 모델 성능":

    st.markdown("### 모델 성능 분석")
    r = metrics['report']

    m1, m2, m3, m4 = st.columns(4)
    for col_obj, label, val, color in [
        (m1, "정확도 Accuracy",  f"{metrics['accuracy']*100:.2f}%", "#00D4AA"),
        (m2, "AUC-ROC",         f"{metrics['auc']:.4f}",           "#00D4AA"),
        (m3, "스팸 Precision",  f"{r['스팸']['precision']*100:.1f}%","#E6EDF3"),
        (m4, "스팸 Recall",     f"{r['스팸']['recall']*100:.1f}%",  "#E6EDF3"),
    ]:
        col_obj.markdown(f"""
        <div class='pg-card' style='text-align:center;padding:18px 12px;'>
          <div class='pg-label'>{label}</div>
          <div style='font-family:IBM Plex Mono,monospace;font-size:1.9rem;
                      font-weight:500;color:{color};margin-top:6px;'>{val}</div>
        </div>
        """, unsafe_allow_html=True)

    c_left, c_right = st.columns(2, gap="large")

    with c_left:
        st.markdown("#### 혼동 행렬")
        fig, ax = plt.subplots(figsize=(5, 4), facecolor='#161B22')
        ax.set_facecolor('#161B22')
        cm = metrics['cm']
        ax.imshow(cm, cmap='Blues', aspect='auto')
        ax.set_xticks([0,1]); ax.set_yticks([0,1])
        ax.set_xticklabels(['정상','스팸'], color='#8B949E', fontsize=11)
        ax.set_yticklabels(['정상','스팸'], color='#8B949E', fontsize=11)
        ax.set_xlabel('예측값', color='#8B949E', fontsize=10)
        ax.set_ylabel('실제값', color='#8B949E', fontsize=10)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f'{cm[i,j]}', ha='center', va='center',
                        color='white' if cm[i,j] > cm.max()/2 else '#8B949E',
                        fontsize=18, fontweight='500')
        ax.spines[:].set_color('#21262D')
        plt.tight_layout(pad=1)
        st.pyplot(fig)
        plt.close()

    with c_right:
        st.markdown("#### ROC 커브")
        fig, ax = plt.subplots(figsize=(5, 4), facecolor='#161B22')
        ax.set_facecolor('#161B22')
        ax.plot(metrics['fpr'], metrics['tpr'], color='#00D4AA', linewidth=2,
                label=f"AUC = {metrics['auc']:.4f}")
        ax.fill_between(metrics['fpr'], metrics['tpr'], alpha=0.08, color='#00D4AA')
        ax.plot([0,1],[0,1],'--', color='#3D444D', linewidth=1, label='랜덤')
        ax.tick_params(colors='#8B949E', labelsize=9)
        ax.set_xlabel('False Positive Rate', color='#8B949E', fontsize=9)
        ax.set_ylabel('True Positive Rate',  color='#8B949E', fontsize=9)
        ax.spines[:].set_color('#21262D')
        ax.legend(facecolor='#161B22', edgecolor='#21262D', labelcolor='#8B949E', fontsize=9)
        ax.grid(True, color='#21262D', linewidth=0.5)
        plt.tight_layout(pad=1)
        st.pyplot(fig)
        plt.close()

    st.markdown("#### 회귀 계수 — 스팸 판별 영향도")
    show = pd.concat([coef.nlargest(8), coef.nsmallest(5)]).sort_values(ascending=True)
    short = [n.replace('word_freq_','').replace('char_freq_','')
              .replace('capital_run_length_','cap_') for n in show.index]
    fig, ax = plt.subplots(figsize=(10, 4.5), facecolor='#161B22')
    ax.set_facecolor('#161B22')
    ax.barh(short, show.values,
            color=['#FF4B6E' if v > 0 else '#00D4AA' for v in show.values], alpha=0.85)
    ax.axvline(0, color='#3D444D', linewidth=1)
    ax.tick_params(colors='#8B949E', labelsize=9)
    ax.set_xlabel('회귀 계수  (빨강=스팸 방향 / 민트=정상 방향)', color='#8B949E', fontsize=9)
    ax.spines[:].set_color('#21262D')
    ax.grid(axis='x', color='#21262D', linewidth=0.4, alpha=0.6)
    plt.tight_layout(pad=1.2)
    st.pyplot(fig)
    plt.close()

# ══════════════════════════════════════════════════════════════
# 페이지 3 — 데이터 탐색
# ══════════════════════════════════════════════════════════════
elif page == "🔬 데이터 탐색":

    st.markdown("### 데이터 탐색 (EDA)")

    c1, c2 = st.columns([1, 2], gap="large")
    with c1:
        st.markdown("#### 스팸 비율")
        fig, ax = plt.subplots(figsize=(4, 4), facecolor='#161B22')
        ax.set_facecolor('#161B22')
        ax.pie([len(ham_df), len(spam_df)], labels=['정상','스팸'],
               colors=['#00D4AA','#FF4B6E'], autopct='%1.1f%%', startangle=90,
               textprops={'color':'#8B949E','fontsize':10},
               wedgeprops={'linewidth':2,'edgecolor':'#0D1117'})
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    with c2:
        st.markdown("#### 주요 단어 빈도 — 스팸 vs 정상")
        words   = ['word_freq_free','word_freq_money','word_freq_your',
                   'word_freq_email','word_freq_credit','word_freq_remove']
        short_w = [w.replace('word_freq_','') for w in words]
        x = np.arange(len(words))
        fig, ax = plt.subplots(figsize=(7, 3.5), facecolor='#161B22')
        ax.set_facecolor('#161B22')
        ax.bar(x-0.2, ham_df[words].mean().values,  0.38, label='정상', color='#00D4AA', alpha=0.8)
        ax.bar(x+0.2, spam_df[words].mean().values, 0.38, label='스팸',  color='#FF4B6E', alpha=0.8)
        ax.set_xticks(x); ax.set_xticklabels(short_w, color='#8B949E', fontsize=9)
        ax.tick_params(colors='#8B949E', labelsize=9)
        ax.set_ylabel('평균 빈도 (%)', color='#8B949E', fontsize=9)
        ax.spines[:].set_color('#21262D')
        ax.grid(axis='y', color='#21262D', linewidth=0.4, alpha=0.6)
        ax.legend(facecolor='#161B22', edgecolor='#21262D', labelcolor='#8B949E', fontsize=9)
        plt.tight_layout(pad=1)
        st.pyplot(fig)
        plt.close()

    st.markdown("#### 상관관계 히트맵 (주요 변수)")
    key_cols = ['word_freq_free','word_freq_money','word_freq_your',
                'word_freq_remove','word_freq_credit',
                'char_freq_!','char_freq_$',
                'capital_run_length_average','capital_run_length_total','spam']
    corr = df[key_cols].corr()
    fig, ax = plt.subplots(figsize=(10, 6), facecolor='#161B22')
    ax.set_facecolor('#161B22')
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='coolwarm',
                center=0, vmin=-1, vmax=1, linewidths=0.5,
                annot_kws={'size':9,'color':'#E6EDF3'}, ax=ax,
                cbar_kws={'shrink':0.7})
    ax.tick_params(colors='#8B949E', labelsize=9)
    ax.set_xticklabels(
        [t.get_text().replace('word_freq_','').replace('char_freq_','')
                     .replace('capital_run_length_','cap_')
         for t in ax.get_xticklabels()],
        color='#8B949E', fontsize=8, rotation=30, ha='right')
    ax.set_yticklabels(
        [t.get_text().replace('word_freq_','').replace('char_freq_','')
                     .replace('capital_run_length_','cap_')
         for t in ax.get_yticklabels()],
        color='#8B949E', fontsize=8)
    plt.tight_layout(pad=1)
    st.pyplot(fig)
    plt.close()

    st.markdown("#### 느낌표(!) 빈도 분포")
    fig, ax = plt.subplots(figsize=(10, 3), facecolor='#161B22')
    ax.set_facecolor('#161B22')
    ax.hist(ham_df['char_freq_!'],  bins=50, color='#00D4AA', alpha=0.65, label='정상', density=True)
    ax.hist(spam_df['char_freq_!'], bins=50, color='#FF4B6E', alpha=0.65, label='스팸',  density=True)
    ax.set_xlim(0, 2)
    ax.set_xlabel('느낌표 빈도 (%)', color='#8B949E', fontsize=9)
    ax.set_ylabel('밀도', color='#8B949E', fontsize=9)
    ax.tick_params(colors='#8B949E', labelsize=9)
    ax.spines[:].set_color('#21262D')
    ax.grid(axis='y', color='#21262D', linewidth=0.4, alpha=0.6)
    ax.legend(facecolor='#161B22', edgecolor='#21262D', labelcolor='#8B949E', fontsize=9)
    plt.tight_layout(pad=1)
    st.pyplot(fig)
    plt.close()