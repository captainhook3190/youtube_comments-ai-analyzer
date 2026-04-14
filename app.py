import streamlit as st
import pandas as pd
from googleapiclient.discovery import build
from wordcloud import WordCloud
import matplotlib.pyplot as plt
from kiwipiepy import Kiwi
from transformers import pipeline
from notion_client import Client
import re

# ==========================================================
# 1. API 키 및 설정 (본인의 정보를 입력하세요)
# ==========================================================
YOUTUBE_API_KEY = 'AIzaSyAe309VgdZ_xVGuJhl5b9TuN5vjGSbznxc'

# 노션 설정 (노션 개발자 페이지에서 발급받은 토큰과 데이터베이스 ID)
NOTION_TOKEN = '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'
DATABASE_ID = '342bb1d07e18804d91f5c67273ccf135'

# ==========================================================
# 2. 리소스 로드 (캐싱)
# ==========================================================
@st.cache_resource
def load_sentiment_model():
    return pipeline("sentiment-analysis", model="jaehyeong/koelectra-base-v3-generalized-sentiment-analysis")

@st.cache_resource
def load_kiwi():
    return Kiwi()

# ==========================================================
# 3. 핵심 기능 함수
# ==========================================================
def get_comments(video_id, max_count):
    youtube = build('youtube', 'v3', developerKey=YOUTUBE_API_KEY)
    comments = []
    next_page_token = None

    while len(comments) < max_count:
        request = youtube.commentThreads().list(
            part="snippet", videoId=video_id, maxResults=100, pageToken=next_page_token
        )
        response = request.execute()
        for item in response['items']:
            snippet = item['snippet']['topLevelComment']['snippet']
            clean_text = re.sub(r'<[^>]+>', ' ', snippet['textDisplay']).replace('\n', ' ').strip()
            comments.append({
                '작성자': snippet['authorDisplayName'],
                '댓글내용': clean_text,
                '좋아요': snippet['likeCount']
            })
            if len(comments) >= max_count: break
        next_page_token = response.get('nextPageToken')
        if not next_page_token: break
    return pd.DataFrame(comments)

def save_to_notion(df):
    notion = Client(auth=NOTION_TOKEN)
    for _, row in df.iterrows():
        try:
            notion.pages.create(
                parent={"database_id": DATABASE_ID},
                properties={
                    "작성자": {"title": [{"text": {"content": str(row['작성자'])}}]},
                    "감성분석": {"rich_text": [{"text": {"content": row['감성분석']}}]},
                    "좋아요": {"number": int(row['좋아요'])},
                    "댓글내용": {"rich_text": [{"text": {"content": str(row['댓글내용'])[:2000]}}]}
                }
            )
        except Exception as e:
            st.error(f"노션 저장 중 오류: {e}")
            break

# ==========================================================
# 4. 스트림릿 UI (상태 관리 적용 버전)
# ==========================================================
st.set_page_config(page_title="유튜브 AI 분석 & 노션 저장", layout="wide")
st.title("🚀 유튜브 댓글 AI 분석 & 노션 연동 서비스")

# 데이터 보관용 세션 상태 초기화
if 'analysis_result' not in st.session_state:
    st.session_state.analysis_result = None

url = st.text_input("분석할 유튜브 URL 입력:")
target_count = st.sidebar.slider("수집 개수", 50, 500, 100)

# 첫 번째 버튼: 분석 실행
if st.button("🚀 분석 시작"):
    video_id = re.search(r'(?:v=|\/)([0-9A-Za-z_-]{11})', url)
    if video_id:
        video_id = video_id.group(1)
        with st.spinner("AI 분석 진행 중..."):
            df = get_comments(video_id, target_count)
            
            # 감성 분석
            model = load_sentiment_model()
            df['감성분석'] = df['댓글내용'].apply(lambda x: "긍정" if model(x[:150])[0]['label'] in ['1', 'LABEL_1', 'POSITIVE'] else "부정")
            
            # 분석 결과를 세션 상태에 저장
            st.session_state.analysis_result = df
    else:
        st.error("URL을 확인해 주세요.")

# 분석 결과가 세션에 있을 때만 화면에 표시
if st.session_state.analysis_result is not None:
    df = st.session_state.analysis_result
    
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("📋 분석 결과")
        st.dataframe(df)
        
        # 두 번째 버튼: 이제 이 버튼을 눌러도 데이터가 사라지지 않습니다!
        if st.button("📌 노션 데이터베이스로 전송"):
            with st.spinner("노션으로 데이터를 보내는 중..."):
                save_to_notion(df)
                st.success("✅ 노션 저장 완료!")
    
    with col2:
        st.subheader("☁️ 워드클라우드")
        kiwi = load_kiwi()
        full_text = " ".join(df['댓글내용'].astype(str))
        nouns = [t.form for t in kiwi.tokenize(full_text) if t.tag.startswith('N') and len(t.form) > 1]
        if nouns:
            wc = WordCloud(font_path='C:/Windows/Fonts/malgun.ttf', background_color='white').generate(" ".join(nouns))
            fig, ax = plt.subplots()
            ax.imshow(wc, interpolation='bilinear')
            ax.axis("off")
            st.pyplot(fig)