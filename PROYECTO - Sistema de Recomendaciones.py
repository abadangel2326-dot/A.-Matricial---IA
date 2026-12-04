import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import OneHotEncoder
import numpy as np

data = {
    'Titulo': [
        'Fly Me to the Moon', 'Ain’t That a Kick in the Head', 'Take Five',
        'Autumn Leaves', 'What a Wonderful World', 'El triste',
        'Un beso y una flor', 'Vivir así es morir de amor', 'Amor eterno',
        'La incondicional', 'Billie Jean', 'Beat It',
        'I’m Yours', 'Let It Be', 'Take Me Home, Country Roads'
    ],
    'Artista' : [
        'Frank Sinatra', 'Dean Martin', 'The Dave Brubeck Quartet' ,
        'Cannonball Adderley', 'Louis Armstrong', 'José José',
        'Nino Bravo', 'Camilo Sesto', 'Rocío Dúrcal',
        'Luis Miguel', 'Michael Jackson', 'Michael Jackson',
        'Jason Mraz', 'The Beatles', 'John Denver'
    ],
    'Género' : [
        'Jazz', 'Jazz', 'Jazz',
        'Jazz', 'Jazz', 'Balada en español',
        'Balada en español', 'Balada en español', 'Balada en español',
        'Balada en español', 'Pop', 'Pop',
        'Pop', 'Pop Rock', 'Country'
    ],
    'Rating' : [
        9.5, 9.0, 9.3,
        9.1, 9.7, 9.8,
        9.5, 9.4, 9.7,
        9.3, 9.8, 9.5,
        8.8, 9.8, 9.4
    ],
    'BPM' : [
        119, 128, 170,
        120, 76, 82,
        120, 120, 88,
        90, 117, 138,
        76, 143, 82
    ]
}

df = pd.DataFrame(data)

encoder = OneHotEncoder(sparse_output= False)
genero_encoder = encoder.fit_transform(df[['Género']])

rating_bpm = df[['Rating', 'BPM']].values

matriz_caracteristicas = np.hstack((rating_bpm, genero_encoder))

matriz_similitud = cosine_similarity(matriz_caracteristicas)

similarity_df = pd.DataFrame(matriz_similitud, index=df['Titulo'], columns=df['Titulo'])

def recomendar_canciones(cancion):
    similar_songs = similarity_df[cancion].sort_values(ascending=False).head(4)
    return similar_songs

cancion_usuario = 'La incondicional'
print(f"\nRecomendaciones basadas en ' {cancion_usuario}':")
print(recomendar_canciones(cancion_usuario))

