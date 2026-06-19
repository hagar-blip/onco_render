import h5py
import json
import shutil


MODEL_PATH = "app/ai_models/breast/quality_gate_best.h5"
NEW_PATH = "app/ai_models/breast/quality_gate_fixed.h5"


# نعمل نسخة من الموديل الأصلي
shutil.copy(MODEL_PATH, NEW_PATH)


def clean_config(obj):
    if isinstance(obj, dict):

        # حذف خصائص Keras 3 غير المتوافقة
        obj.pop("optional", None)
        obj.pop("quantization_config", None)
        obj.pop("registered_name", None)
        obj.pop("module", None)

        # تحويل DTypePolicy إلى dtype عادي
        if "dtype" in obj:
            dtype = obj["dtype"]

            if (
                isinstance(dtype, dict)
                and dtype.get("class_name") == "DTypePolicy"
            ):
                obj["dtype"] = dtype["config"]["name"]

        # إصلاح InputLayer
        if obj.get("class_name") == "InputLayer":
            config = obj.get("config", {})

            if "batch_shape" in config:
                shape = config["batch_shape"]

                # تحويل batch_shape إلى input_shape
                if isinstance(shape, list) and len(shape) > 1:
                    config["input_shape"] = shape[1:]

                del config["batch_shape"]

        # تنظيف العناصر الداخلية
        for value in obj.values():
            clean_config(value)

    elif isinstance(obj, list):
        for item in obj:
            clean_config(item)


# فتح ملف H5 وتعديل الـ model_config
with h5py.File(NEW_PATH, "r+") as f:

    config = json.loads(f.attrs["model_config"])

    clean_config(config)

    del f.attrs["model_config"]

    f.attrs["model_config"] = json.dumps(config)


print("DONE ✅")
print("New model saved as:")
print(NEW_PATH)