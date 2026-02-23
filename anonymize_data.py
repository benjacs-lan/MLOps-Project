import pandas as pd
import numpy as np
from faker import Faker
import hashlib

# Inicializamos Faker para generar datos ficticios
fake = Faker()

def anonymize_dataset(input_csv, output_csv):
    print(f"Leyendo dataset original: {input_csv}...")
    df = pd.read_csv(input_csv)
    
    # -------------------------------------------------------------
    # 1. Anónimización Total & 3. Preservación Lógica
    # Usamos diccionarios para guardar los valores reales que ya hemos mapeado.
    # Así, si "User A" aparece en 5 filas, se le asignará el
    # mismo nombre falso en todas para no romper la lógica de entrenamiento.
    # -------------------------------------------------------------
    name_map = {}
    email_map = {}
    phone_map = {}
    address_map = {}
    
    def replace_with_fake(value, mapping_dict, fake_func):
        if pd.isna(value):
            return value
        # Si no hemos visto este valor antes, generamos uno falso y lo guardamos
        if value not in mapping_dict:
            mapping_dict[value] = fake_func()
        return mapping_dict[value]

    # Reemplazamos las columnas de Información Personal (PII) solo si existen
    pii_columns = {
        'name': (name_map, fake.name),
        'client_name': (name_map, fake.name),
        'email': (email_map, fake.email),
        'phone': (phone_map, fake.phone_number),
        'phone_number': (phone_map, fake.phone_number),
        'address': (address_map, fake.address)
    }

    for col, (mapper, fake_generator) in pii_columns.items():
        if col in df.columns:
            df[col] = df[col].apply(lambda x: replace_with_fake(x, mapper, fake_generator))
            
    # -------------------------------------------------------------
    # 2. Ofuscación de Identidades (IDs)
    # Buscamos columnas que puedan contener identificadores de usuario (ej: user_id)
    # y los transformamos en un hash irreversible utilizando su valor original.
    # -------------------------------------------------------------
    id_columns = [col for col in df.columns if 'id' in col.lower() and col not in ['condition', 'bed_bath_ratio']]
    for col in id_columns:
        # Se genera un short hash (12 caracteres) por el string del ID original
        df[col] = df[col].apply(
            lambda x: hashlib.sha256(str(x).encode()).hexdigest()[:12] if pd.notna(x) else x
        )

    # -------------------------------------------------------------
    # 4. Escalado Sintético de precios/salarios exactos
    # Agregamos ruido aleatorio (ej: +/- 5%) a montos financieros para 
    # desvincularlos de la realidad protegiendo los perfiles.
    # -------------------------------------------------------------
    # Protegiendo 'price' 
    if 'price' in df.columns:
        # Generamos ruido uniforme entre -0.05 (-5%) y +0.05 (+5%)
        noise = np.random.uniform(-0.05, 0.05, size=len(df))
        df['price'] = (df['price'] * (1 + noise)).round(2)
        
    # Protegiendo 'price_per_sqft' u otros valores en el dataset transformado
    if 'price_per_sqft' in df.columns:
        noise = np.random.uniform(-0.05, 0.05, size=len(df))
        df['price_per_sqft'] = (df['price_per_sqft'] * (1 + noise)).round(2)

    # -------------------------------------------------------------
    # Guardado del archivo limpio
    # -------------------------------------------------------------
    df.to_csv(output_csv, index=False)
    print(f"✅ ¡Dataset limpio y anonimizado guardado exitosamente en: {output_csv}!\n")

if __name__ == "__main__":
    # Generamos los datasets anonimizados para cada etapa
    
    # 1. Dataset Crudo (Raw)
    anonymize_dataset(
        input_csv='data/raw/house_data.csv',
        output_csv='data/raw/dataset_anonimizado.csv'
    )
    
    # 2. Dataset Procesado (Processed)
    anonymize_dataset(
        input_csv='data/processed/transformed.csv',
        output_csv='data/processed/dataset_anonimizado.csv'
    )
