import streamlit as st
import pandas as pd
import os
from google import genai

# 從你原本的程式碼中引入需要的函數與資料結構
# (請確保你原本的檔案名稱是 fitness_personalized_pipeline_v2.py)
from fitness_personalized_pipeline_v2 import (
    UserInput, GoalInput, load_and_prepare_fitness, build_cluster_model,
    summarize_clusters, build_activity_classifier, recommend_foods,
    localize_food_text, generate_action_suggestions, estimate_goal_days,
    recommend_programs, cluster_label, explain_cluster_assignment, FITNESS_PATH, FOOD_PATH, generate_llm_meal_plan,
    what_if_analysis
)

# --- 網頁基本設定 ---
st.set_page_config(page_title="個人化健身與營養決策系統", page_icon="🏋️‍♂️", layout="wide")

st.title("🏋️‍♂️ AI 健身與營養決策支援系統")
st.markdown("這套系統將根據您的生活型態、活動數據與目標，提供可解釋的訓練建議與專屬菜單。")

# --- 側邊欄：使用者輸入區 ---
st.sidebar.header("👤 你的個人資料")
age = st.sidebar.number_input("年齡", min_value=10, max_value=100, value=24)
gender = st.sidebar.selectbox("性別", ["Male", "Female"])
height_cm = st.sidebar.number_input("身高 (cm)", value=170.0)
weight_kg = st.sidebar.number_input("體重 (kg)", value=68.0)

st.sidebar.header("📊 活動與生活數據")
steps = st.sidebar.slider("每日步數", 0, 30000, 6500, step=500)
sleep_hours = st.sidebar.slider("睡眠時數", 0.0, 12.0, 6.5, step=0.5)
heart_rate_avg = st.sidebar.number_input("平均心率", value=78)
workout_type = st.sidebar.selectbox("運動類型", ["Walking", "Weightlifting", "Running", "No Workout"])
workout_duration = st.sidebar.slider("運動時長 (分鐘)", 0, 180, 25, step=5)

st.sidebar.header("🎯 健身目標")
goal_type = st.sidebar.radio("目標", ["減重", "增肌"])
target_change_kg = st.sidebar.number_input("目標變化量 (kg)", value=3.0, step=0.5)
daily_diet_adjust_kcal = st.sidebar.number_input("每日飲食調整預期 (kcal)", value=250.0, step=50.0)

# --- 執行按鈕 ---
if st.sidebar.button("產生個人化分析報告", type="primary"):
    
    # st.spinner 會在運算時顯示轉圈圈動畫
    with st.spinner("模型運算與資料分析中，請稍候..."):
        
        # 1. 封裝成你原本定義的 DataClass
        user = UserInput(
            age=age, gender=gender, height_cm=height_cm, weight_kg=weight_kg,
            steps=steps, sleep_hours=sleep_hours, heart_rate_avg=heart_rate_avg,
            workout_type=workout_type, workout_duration_minutes=workout_duration
        )
        goal = GoalInput(
            goal_type=goal_type, target_change_kg=target_change_kg, 
            daily_diet_adjust_kcal=daily_diet_adjust_kcal
        )

        # ==========================================
        # 這裡放入你原本 run_demo 裡面的 ML 運算邏輯
        # (讀取 CSV、跑 KMeans 分群、Random Forest 預測等)
        # ==========================================
        
        # --- (這裡保留你原本已經寫的 UserInput 和 GoalInput) ---

        # 1. 讀取資料與訓練模型 (這部分速度很快，Streamlit 每次按按鈕都會跑一次)
        fitness = load_and_prepare_fitness(FITNESS_PATH)
        food = pd.read_csv(FOOD_PATH)

        clustered, kmeans, scaler, cluster_features, sil = build_cluster_model(fitness, k=4)
        cluster_profile = summarize_clusters(clustered)
        clf, num_cols, cat_cols, report = build_activity_classifier(clustered)

        # 2. 建立使用者的 DataFrame 並計算 BMI
        user_df = pd.DataFrame([user.__dict__])
        user_df["bmi"] = user_df["weight_kg"] / ((user_df["height_cm"] / 100.0) ** 2)

        # 3. 進行分群與活動等級預測
        cX = user_df[cluster_features]
        cXs = scaler.transform(cX)
        cluster_id = int(kmeans.predict(cXs)[0])
        predicted_level_eng = str(clf.predict(user_df[num_cols + cat_cols])[0])
        
        # 將英文等級轉成中文顯示
        level_map = {"Low": "低活動量", "Medium": "中活動量", "High": "高活動量"}
        predicted_level = level_map.get(predicted_level_eng, predicted_level_eng)

        # 4. 取得分群解釋
        profile_row = cluster_profile[cluster_profile["cluster_id"] == cluster_id].iloc[0]
        profile_name = cluster_label(profile_row)

        # 5. 食物推薦與天數/熱量估算
        if goal.goal_type == "減重":
            food_mode = "fat_loss"
        elif goal.goal_type == "增肌":
            food_mode = "muscle_gain"
        else:
            food_mode = "balanced"
            
        food_rec = recommend_foods(food, mode=food_mode, topn=5)
        goal_est = estimate_goal_days(user, goal)
        whatif_scenarios, best_whatif_name = what_if_analysis(user, goal, float(goal_est.get("estimated_days", 0)))
        program_recs = recommend_programs(user, goal, predicted_level_eng, profile_name, topn=3)
        
        # 整理食物表格供畫面顯示
        food_display = localize_food_text(food_rec).rename(
            columns={
                "Food": "食物", "Category": "類別", "Calories": "熱量",
                "Protein": "蛋白質", "Fat": "脂肪", "Carbs": "碳水", "score": "相似度分數"
            }
        ).round(3)

        # 6. 呼叫 LLM 產生菜單
        llm_meal_plan = generate_llm_meal_plan(goal_est, food_rec)
        
        
       # --- 主畫面：呈現結果區塊 ---
        st.divider()
        
        st.header("一、生活型態與活動分析")
        col1, col2, col3 = st.columns(3)
        col1.metric(label="判定活動等級", value=predicted_level)
        col2.metric(label="生活型態分群", value=profile_name)
        col3.metric(label="BMI 指數", value=f"{user_df['bmi'].iloc[0]:.1f}")
        
        st.header("二、目標達成預估")
        # 從 goal_est 字典中安全取值
        est_days = goal_est.get('estimated_days', 0)
        target_intake = goal_est.get('target_intake', 0)
        
        st.info(f"預估達標時間：約 **{est_days:.0f}** 天")
        st.success(f"建議每日目標攝取熱量：約 **{target_intake:.0f}** 大卡")
        st.caption(goal_est.get('note', ''))

        st.header("三、邊際效益分析（What-if 分析）")
        st.markdown("調整以下任一生活習慣，預估可縮短多少達標天數：")

        # 情境名稱對應中文標籤與 emoji
        scenario_labels = {
            0: ("🚶 每日步數 +2000",  "步數"),
            1: ("🏋️ 運動時長 +15 分鐘", "運動時長"),
            2: ("😴 睡眠 +0.5 小時",   "睡眠"),
        }

        wi_cols = st.columns(3)
        for idx, scenario in enumerate(whatif_scenarios):
            label, short = scenario_labels.get(idx, (scenario['name'], scenario['name']))
            improve = scenario['improve_days']
            new_days = scenario['new_days']
            is_best = scenario['name'] == best_whatif_name
            with wi_cols[idx]:
                st.metric(
                    label=label,
                    value=f"{new_days:.0f} 天",
                    delta=f"-{improve:.1f} 天" if improve > 0 else "無改善",
                    delta_color="inverse",
                )
                if is_best:
                    st.success("✅ 最佳優先策略")

        st.caption("以上為公式估算結果，實際效果因個人狀況而異。")

        st.header("四、營養輔助推薦清單")
        # 顯示互動式 DataFrame
        st.dataframe(food_display, use_container_width=True, hide_index=True)
        st.caption("以上表格依據 Cosine Similarity 計算得出，相似度越高代表營養配比越接近您的目標。")
        
        st.header("五、Top 3 個人化課表推薦")
        if not program_recs:
            st.warning("目前資料庫中沒有適合的課表。")
        else:
            # 用迴圈動態產生推薦課表的折疊面板
            for i, rec in enumerate(program_recs, 1):
                with st.expander(f"推薦課表 {i}：{rec.get('display_title_zh', '個人化訓練計畫')}"):
                    st.write(f"**適合對象：** {rec.get('level')} / {rec.get('primary_goal_zh')} / {rec.get('equipment')}")
                    st.write(f"**課表週期：** {rec.get('program_length')} (每週 {rec.get('training_days_per_week')})")
                    st.write(f"**主要肌群：** {rec.get('major_muscle_groups_zh')}")
                    st.write(f"**代表動作：** {rec.get('representative_exercises_zh')}")
                    st.markdown("---")
                    st.write("**推薦理由：**")
                    for reason in rec.get("reason_lines", []):
                        st.write(f"- {reason}")
        
        st.header("六、LLM 營養師專屬菜單")
        st.markdown(llm_meal_plan)