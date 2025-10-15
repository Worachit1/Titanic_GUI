import tkinter as tk
from tkinter import ttk, messagebox
import numpy as np
import joblib


# โหลดโมเดลที่ train ไว้
model = joblib.load('titanic_nb_model.joblib')

# Embarked mapping (ต้องตรงกับ train)
embarked_map = {'C': 0, 'Q': 1, 'S': 2}

# ฟังก์ชันสำหรับ predict
def predict_survival():
    try:
        import pandas as pd
        sex = 0 if sex_var.get() == 'ชาย' else 1
        # ดึงเฉพาะตัวเลขจาก pclass_var (เช่น '3 (Third Class)' -> '3')
        pclass_str = pclass_var.get()
        pclass_digit = ''.join(filter(str.isdigit, pclass_str))
        pclass = int(pclass_digit)
        age = float(age_var.get())
        sibsp = sibsp_var.get()
        parch = parch_var.get()
        fare = float(fare_var.get())
        embarked = embarked_var.get().strip().upper()
        embarked_code = embarked_map.get(embarked, 0)
        # สร้าง DataFrame พร้อมชื่อคอลัมน์ตรงกับตอน train
        X_input = pd.DataFrame({
            'Pclass': [pclass],
            'Sex': [sex],
            'Age': [age],
            'SibSp': [sibsp],
            'Parch': [parch],
            'Fare': [fare],
            'Embarked': [embarked_code]
        })
        pred = model.predict(X_input)[0]
        
        # แสดงผลแบบสวยงาม
        if pred == 1:
            result_window = tk.Toplevel(root)
            result_window.title('ผลการทำนาย')
            result_window.geometry('340x200')
            result_window.configure(bg='#2ecc71')
            result_window.resizable(True, True)
            
            # Center window
            result_window.transient(root)
            result_window.grab_set()
            
            tk.Label(result_window, text='🎉', font=('Segoe UI Emoji', 56), bg='#2ecc71', fg='white').pack(pady=25)
            tk.Label(result_window, text='รอดชีวิต!', font=('Tahoma', 28, 'bold'), bg='#2ecc71', fg='white').pack()
            tk.Label(result_window, text='โมเดลทำนายว่าผู้โดยสารมีโอกาสรอดชีวิต', 
                    font=('Tahoma', 12), bg='#2ecc71', fg='white').pack(pady=15)
            
            close_btn = tk.Button(result_window, text='ปิด', command=result_window.destroy,
                                 font=('Tahoma', 12, 'bold'), bg='white', fg='#2ecc71',
                                 relief='flat', padx=30, pady=10, cursor='hand2')
            close_btn.pack(pady=10)
        else:
            result_window = tk.Toplevel(root)
            result_window.title('ผลการทำนาย')
            result_window.geometry('450x280')
            result_window.configure(bg='#e74c3c')
            result_window.resizable(True, True)
            
            # Center window
            result_window.transient(root)
            result_window.grab_set()
            
            tk.Label(result_window, text='😢', font=('Segoe UI Emoji', 56), bg='#e74c3c', fg='white').pack(pady=25)
            tk.Label(result_window, text='ไม่รอดชีวิต', font=('Tahoma', 28, 'bold'), bg='#e74c3c', fg='white').pack()
            tk.Label(result_window, text='โมเดลทำนายว่าผู้โดยสารไม่รอดชีวิต', 
                    font=('Tahoma', 12), bg='#e74c3c', fg='white').pack(pady=15)
            
            close_btn = tk.Button(result_window, text='ปิด', command=result_window.destroy,
                                 font=('Tahoma', 12, 'bold'), bg='white', fg='#e74c3c',
                                 relief='flat', padx=30, pady=10, cursor='hand2')
            close_btn.pack(pady=10)
            
    except Exception as e:
        messagebox.showerror('ข้อผิดพลาด', f'ข้อมูลไม่ถูกต้อง: {e}')

def reset_form():
    sex_var.set('ชาย')
    pclass_var.set('3')
    age_var.set('25')
    sibsp_var.set(0)
    parch_var.set(0)
    fare_var.set('7.0')
    embarked_var.set('S')

# สร้าง GUI

root = tk.Tk()
root.title('🚢 Titanic Survival Predictor')
root.geometry('480x560')
root.configure(bg='#0f1419')
root.resizable(True, True)

# --- Scrollable main area ---

# Use grid to make canvas and scrollbar fill the window
root.grid_rowconfigure(0, weight=1)
root.grid_columnconfigure(0, weight=1)
main_canvas = tk.Canvas(root, bg='#0f1419', highlightthickness=0)
main_canvas.grid(row=0, column=0, sticky='nsew')
scrollbar = ttk.Scrollbar(root, orient='vertical', command=main_canvas.yview)
scrollbar.grid(row=0, column=1, sticky='ns')
main_canvas.configure(yscrollcommand=scrollbar.set)

# Create a frame inside the canvas
main_frame = ttk.Frame(main_canvas, style='TFrame')
main_canvas.create_window((0, 0), window=main_frame, anchor='nw', tags='main_frame_window')

# Update scrollregion when widgets are added

# --- Make main_frame expand to canvas width ---
def on_configure(event):
    main_canvas.configure(scrollregion=main_canvas.bbox('all'))
    # Set main_frame width to match canvas width
    canvas_width = event.width
    main_canvas.itemconfig('main_frame_window', width=canvas_width)
main_frame.bind('<Configure>', on_configure)
main_canvas.bind('<Configure>', lambda e: main_canvas.itemconfig('main_frame_window', width=e.width))

# Create window with a tag for resizing
main_canvas.delete('all')
main_canvas.create_window((0, 0), window=main_frame, anchor='nw', tags='main_frame_window')


# ปรับธีม ttk
style = ttk.Style()
style.theme_use('clam')

# กำหนดสีและธีม
style.configure('TFrame', background='#0f1419')
style.configure('Card.TFrame', background='#1a2332', relief='flat')
style.configure('Title.TLabel', background='#0f1419', foreground='#00d9ff', font=('Tahoma', 32, 'bold'))
style.configure('Subtitle.TLabel', background='#0f1419', foreground='#8b95a5', font=('Tahoma', 11))
style.configure('Header.TLabel', background='#1a2332', foreground='#00d9ff', font=('Tahoma', 13, 'bold'))
style.configure('Field.TLabel', background='#1a2332', foreground='#e4e7eb', font=('Tahoma', 11), padding=(5, 8))

style.configure('TCombobox', fieldbackground='#2d3748', background='#2d3748', 
                foreground='#e4e7eb', arrowcolor='#00d9ff', borderwidth=1, padding=10)
style.map('TCombobox', fieldbackground=[('readonly', '#2d3748')])

style.configure('Custom.TEntry', fieldbackground='#2d3748', foreground='#e4e7eb', 
                borderwidth=1, padding=10, relief='flat')

style.configure('Action.TButton', background='#00d9ff', foreground='#0f1419', 
                font=('Tahoma', 14, 'bold'), borderwidth=0, padding=15)
style.map('Action.TButton', background=[('active', '#00b8d4'), ('pressed', '#0097a7')])

style.configure('Secondary.TButton', background='#2d3748', foreground='#e4e7eb', 
                font=('Tahoma', 11), borderwidth=0, padding=8)
style.map('Secondary.TButton', background=[('active', '#3d4758'), ('pressed', '#4d5768')])

# Header Frame
header_frame = ttk.Frame(main_frame, style='TFrame')
header_frame.pack(fill='x', pady=(25, 5))

title_label = ttk.Label(header_frame, text='🚢 TITANIC', style='Title.TLabel')
title_label.pack()
subtitle_label = ttk.Label(header_frame, text='Survival Prediction System • Powered by Naive Bayes ML', 
                          style='Subtitle.TLabel')
subtitle_label.pack(pady=(5, 0))

# Main Card Container
card_container = ttk.Frame(main_frame, style='Card.TFrame', padding=35)
card_container.pack(padx=40, pady=20, fill='both', expand=True)

# Section Header
section_header = ttk.Label(card_container, text='📋 ข้อมูลผู้โดยสาร', style='Header.TLabel')
section_header.grid(row=0, column=0, columnspan=2, pady=(0, 20), sticky='W')

# ตัวแปร
sex_var = tk.StringVar(value='ชาย')
pclass_var = tk.StringVar(value='3')
age_var = tk.StringVar(value='25')
sibsp_var = tk.IntVar(value=0)
parch_var = tk.IntVar(value=0)
fare_var = tk.StringVar(value='7.0')
embarked_var = tk.StringVar(value='S')

# เพศ
ttk.Label(card_container, text='👤 เพศ:', style='Field.TLabel').grid(row=1, column=0, sticky='W', pady=8)
sex_cb = ttk.Combobox(card_container, textvariable=sex_var, values=['ชาย', 'หญิง'], 
                     state='readonly', width=25, font=('Tahoma', 11))
sex_cb.grid(row=1, column=1, pady=8, sticky='EW')

# ชั้นโดยสาร
ttk.Label(card_container, text='🎫 ชั้นโดยสาร:', style='Field.TLabel').grid(row=2, column=0, sticky='W', pady=8)
pclass_cb = ttk.Combobox(card_container, textvariable=pclass_var, 
                        values=['1 (First Class)', '2 (Second Class)', '3 (Third Class)'], 
                        state='readonly', width=25, font=('Tahoma', 11))
pclass_cb.set('3 (Third Class)')
pclass_cb.grid(row=2, column=1, pady=8, sticky='EW')

# แก้ไข callback เพื่อดึงเฉพาะตัวเลข
def update_pclass(*args):
    val = pclass_cb.get()
    if val:
        pclass_var.set(val[0])

pclass_cb.bind('<<ComboboxSelected>>', update_pclass)

# อายุ
ttk.Label(card_container, text='📅 อายุ:', style='Field.TLabel').grid(row=3, column=0, sticky='W', pady=8)
age_entry = ttk.Entry(card_container, textvariable=age_var, width=28, font=('Tahoma', 11), style='Custom.TEntry')
age_entry.grid(row=3, column=1, pady=8, sticky='EW')

# พี่น้อง/คู่สมรส
ttk.Label(card_container, text='👨‍👩‍👧 พี่น้อง/คู่สมรส:', style='Field.TLabel').grid(row=4, column=0, sticky='W', pady=8)
sibsp_frame = ttk.Frame(card_container, style='Card.TFrame')
sibsp_frame.grid(row=4, column=1, pady=8, sticky='W')

def sibsp_inc(): sibsp_var.set(min(sibsp_var.get()+1, 8))
def sibsp_dec(): sibsp_var.set(max(sibsp_var.get()-1, 0))

ttk.Button(sibsp_frame, text='−', width=3, command=sibsp_dec, style='Secondary.TButton').pack(side='left', padx=2)
sibsp_label = ttk.Label(sibsp_frame, textvariable=sibsp_var, width=5, anchor='center', 
                       font=('Tahoma', 13, 'bold'), background='#2d3748', foreground='#00d9ff')
sibsp_label.pack(side='left', padx=8)
ttk.Button(sibsp_frame, text='+', width=3, command=sibsp_inc, style='Secondary.TButton').pack(side='left', padx=2)

# พ่อแม่/ลูก
ttk.Label(card_container, text='👪 พ่อแม่/ลูก:', style='Field.TLabel').grid(row=5, column=0, sticky='W', pady=8)
parch_frame = ttk.Frame(card_container, style='Card.TFrame')
parch_frame.grid(row=5, column=1, pady=8, sticky='W')

def parch_inc(): parch_var.set(min(parch_var.get()+1, 6))
def parch_dec(): parch_var.set(max(parch_var.get()-1, 0))

ttk.Button(parch_frame, text='−', width=3, command=parch_dec, style='Secondary.TButton').pack(side='left', padx=2)
parch_label = ttk.Label(parch_frame, textvariable=parch_var, width=5, anchor='center', 
                       font=('Tahoma', 13, 'bold'), background='#2d3748', foreground='#00d9ff')
parch_label.pack(side='left', padx=8)
ttk.Button(parch_frame, text='+', width=3, command=parch_inc, style='Secondary.TButton').pack(side='left', padx=2)

# ค่าโดยสาร
ttk.Label(card_container, text='💵 ค่าโดยสาร (£):', style='Field.TLabel').grid(row=6, column=0, sticky='W', pady=8)
fare_entry = ttk.Entry(card_container, textvariable=fare_var, width=28, font=('Tahoma', 11), style='Custom.TEntry')
fare_entry.grid(row=6, column=1, pady=8, sticky='EW')

# ท่าเรือ
ttk.Label(card_container, text='⚓ ท่าเรือที่ขึ้น:', style='Field.TLabel').grid(row=7, column=0, sticky='W', pady=8)
embarked_cb = ttk.Combobox(card_container, textvariable=embarked_var, 
                          values=['C (Cherbourg)', 'Q (Queenstown)', 'S (Southampton)'], 
                          state='readonly', width=25, font=('Tahoma', 11))
embarked_cb.set('S (Southampton)')
embarked_cb.grid(row=7, column=1, pady=8, sticky='EW')

# แก้ไข callback เพื่อดึงเฉพาะตัวอักษร
def update_embarked(*args):
    val = embarked_cb.get()
    if val:
        embarked_var.set(val[0])

embarked_cb.bind('<<ComboboxSelected>>', update_embarked)

# Configure grid weights
card_container.columnconfigure(1, weight=1)

# Buttons Frame
button_frame = ttk.Frame(card_container, style='Card.TFrame')
button_frame.grid(row=8, column=0, columnspan=2, pady=(25, 0))

predict_btn = ttk.Button(button_frame, text='🔮 ทำนายโอกาสรอดชีวิต', command=predict_survival, 
                        style='Action.TButton', cursor='hand2')
predict_btn.pack(side='left', padx=5)

reset_btn = ttk.Button(button_frame, text='🔄 รีเซ็ต', command=reset_form, 
                      style='Secondary.TButton', cursor='hand2')
reset_btn.pack(side='left', padx=5)


# Footer (use grid instead of pack)
footer = ttk.Label(root, text='Accuracy: 82.89% | Model: Gaussian Naive Bayes', 
                  background='#0f1419', foreground='#5a6270', font=('Tahoma', 9))
footer.grid(row=1, column=0, columnspan=2, sticky='ew', pady=(0, 15))

root.mainloop()
