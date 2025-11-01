import json
import os
import pickle
from django.db import connection

from django.conf import settings
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt

# xử lý đường dẫn đến file mô hình được lưu trước đó
MODEL_REL_PATH = os.path.join(settings.BASE_DIR, 'resources', 'models', 'model_cls_iris_v1.0.pkl')

_model = None  # Khai báo mô hình, giả sử là None
TABLE_NAME = 'iris_table'

def get_model():
    """
    Nạp mô hình trước đó
    Load model lazily"""
    global _model
    if _model is None:
        if not os.path.exists(MODEL_REL_PATH):
            raise FileNotFoundError(f"Model file not found at {MODEL_REL_PATH}")
        with open(MODEL_REL_PATH, 'rb') as f:
            _model = pickle.load(f)
    return _model


@csrf_exempt
def predict_view(request):
    """ Xử lý việc triệu gọi mô hình
    Lấy dữ liệu từ body của request
   """
    if request.method != 'POST':
        return JsonResponse({'error': 'Only POST is allowed'}, status=405)

    try:
        data = json.loads(request.body.decode('utf-8'))
    except Exception:
        return JsonResponse({'error': 'Invalid JSON body'}, status=400)

    features = data.get('features') # lấy body đính kèm

    if not isinstance(features, list):
        return JsonResponse({'error': "Request JSON must include a 'features' array"}, status=400)

    if len(features) != 4: # do số features trong trường hợp cụ thể này là 4
        return JsonResponse({'error': 'Expected 4 feature values in the features array'}, status=400)

    try:
        # convert to floats
        x = [float(v) for v in features]
    except Exception:
        return JsonResponse({'error': 'All feature values must be numeric'}, status=400)

    try:
        model = get_model()
        # scikit-learn expects 2D array for single sample
        pred = model.predict([x])
        # Ensure JSON serializable
        prediction_value = pred[0].item() if hasattr(pred[0], "item") else pred[0]
        saved = True
        try:
            save_sample(x, prediction_value)
        except Exception as e:
            # Do not fail the request if logging fails; just report status
            saved = False
        return JsonResponse({'prediction': prediction_value, 'saved': saved})
        # return JsonResponse({'prediction': prediction_value})
    except FileNotFoundError as e:
        return JsonResponse({'error': str(e)}, status=500)
    except Exception as e:
        return JsonResponse({'error': f'Prediction failed: {e.__class__.__name__}: {e}'}, status=500)




def ensure_table_exists():
    """Create the table with exactly 4 REAL feature columns and 1 target if it does not exist.
    - features tương ứng sepal_length,sepal_width,petal_length,petal_width
    - taget là species
    """
    with connection.cursor() as cursor:
        cursor.execute(
            f""" 
            CREATE TABLE IF NOT EXISTS {TABLE_NAME} ( 
                sepal_length REAL NOT NULL, 
                sepal_width REAL NOT NULL, 
                petal_length REAL NOT NULL, 
                petal_width REAL NOT NULL, 
                species text NOT NULL 
            ) 
            """
        )


def save_sample(features, prediction):
    """Persist a single 4-feature sample anmd 1 target to SQLite.
    features: list[float] of length 4
    target: str
    """
    if not isinstance(features, list) or len(features) != 4:
        raise ValueError('features must be a list of 4 numeric values')

    ensure_table_exists()
    sql = (
        f"INSERT INTO {TABLE_NAME} ("
        f"sepal_length,sepal_width,petal_length,petal_width, species) VALUES (?, ?, ?, ?, ?)"
    )
    params = features + [prediction]
    with connection.cursor() as cursor:
        cursor.execute(sql, params)
