import cv2
import numpy as np
import streamlit as st
from PIL import Image
import tempfile
import os

def read_answer_sheet(image_path):
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError("Não foi possível carregar a imagem.")

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    lower_green = np.array([40, 40, 40])
    upper_green = np.array([80, 255, 255])
    mask = cv2.inRange(hsv, lower_green, upper_green)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise ValueError("Não foi possível detectar a borda da grade.")

    largest_contour = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(largest_contour)

    grid_img = img[y:y+h, x:x+w]
    grid_gray = cv2.cvtColor(grid_img, cv2.COLOR_BGR2GRAY)

    _, binary = cv2.threshold(grid_gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    kernel = np.ones((3, 3), np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)

    num_questions = 8
    num_options = 4
    row_height = h // num_questions
    col_width = w // num_options

    student_answers = []
    for q in range(num_questions):
        row_start = q * row_height
        marked = None
        for opt in range(num_options):
            col_start = opt * col_width
            cell = binary[row_start:row_start + row_height, col_start:col_start + col_width]
            black_pixels = cv2.countNonZero(cell)
            cell_area = row_height * col_width
            if black_pixels > (cell_area * 0.3):
                if marked is not None:
                    st.warning(f"Múltiplas opções marcadas na questão {q+1}")
                marked = chr(ord('A') + opt)
        student_answers.append(marked)

    return student_answers

def compare_answers(student, teacher):
    if len(student) != len(teacher):
        raise ValueError("As listas de respostas devem ter o mesmo tamanho.")
    correct = 0
    corretas = []
    for i, (s, t) in enumerate(zip(student, teacher)):
        if s == t:
            correct += 1
            corretas.append(str(i+1))
    return correct, corretas

def save_temp_file(uploaded_file):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as temp:
        temp.write(uploaded_file.getbuffer())
        return temp.name

def main():
    st.title("📄 Corretor de Gabarito Automático")
    st.write("Envie as imagens do **gabarito oficial** e da **folha do aluno** para correção.")

    col1, col2 = st.columns(2)
    with col1:
        gabarito_file = st.file_uploader("Gabarito Oficial", type=["jpg", "jpeg", "png", "bmp"], key="gabarito")
    with col2:
        aluno_file = st.file_uploader("Imagem do Aluno", type=["jpg", "jpeg", "png", "bmp"], key="aluno")

    if gabarito_file and aluno_file:
        if st.button("Corrigir"):
            try:
                gabarito_path = save_temp_file(gabarito_file)
                aluno_path = save_temp_file(aluno_file)

                teacher_answers = read_answer_sheet(gabarito_path)
                student_answers = read_answer_sheet(aluno_path)

                if len(teacher_answers) != 8 or len(student_answers) != 8:
                    raise ValueError("As folhas devem conter exatamente 8 questões.")

                correct_count, corretas = compare_answers(student_answers, teacher_answers)

                st.success("Correção realizada com sucesso!")
                st.markdown(f"""
                **Respostas do Gabarito Oficial:** {teacher_answers}  
                **Respostas do Aluno:** {student_answers}  
                **Questões Corretas:** {', '.join(corretas)}  
                **Total de Acertos:** {correct_count} / 8
                """)
            except Exception as e:
                st.error(f"Erro: {str(e)}")

if __name__ == "__main__":
    main()
