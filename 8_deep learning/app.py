import io
import modal

app = modal.App("keras-gradio")

image = modal.Image.debian_slim(python_version="3.11").pip_install(
    "tensorflow-cpu",   # idealnya pin versi sama dengan saat training
    "gradio",
    "pillow",
    "numpy",
    "fastapi[standard]",
)

volume = modal.Volume.from_name("keras-models")

CLASS_NAMES = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
]  # GANTI sesuai modelmu
IMG_SIZE = (28, 28)                            # GANTI sesuai input modelmu


@app.cls(image=image, volumes={"/models": volume}, scaledown_window=120)
class KerasModel:
    @modal.enter()
    def load_model(self):
        import tensorflow as tf
        self.model = tf.keras.models.load_model("/models/model.keras")

    @modal.method()
    def predict(self, img_bytes: bytes) -> dict:
        import numpy as np
        from PIL import Image, ImageOps

        img = Image.open(io.BytesIO(img_bytes)).convert("L")
        arr = np.array(img, dtype="float32")

    # Invert otomatis: kalau tepi gambar terang (latar putih), balik warnanya
        border = np.concatenate([arr[0], arr[-1], arr[:, 0], arr[:, -1]])
        if border.mean() > 127:
            arr = 255.0 - arr

    # Crop ke objek (piksel di atas ambang), lalu buat persegi
        mask = arr > 40
        if mask.any():
            ys, xs = np.where(mask)
            arr = arr[ys.min():ys.max()+1, xs.min():xs.max()+1]
        h, w = arr.shape
        s = max(h, w)
        canvas = np.zeros((s, s), dtype="float32")
        canvas[(s-h)//2:(s-h)//2+h, (s-w)//2:(s-w)//2+w] = arr

        img = Image.fromarray(canvas.astype("uint8")).resize((28, 28))
        x = np.array(img, dtype="float32") / 255.0
        x = x.reshape(1, 28, 28, 1)

        probs = self.model.predict(x, verbose=0)[0]
        return {name: float(p) for name, p in zip(CLASS_NAMES, probs)}


@app.function(image=image, max_containers=1)
@modal.concurrent(max_inputs=100)
@modal.asgi_app()
def ui():
    import gradio as gr
    from fastapi import FastAPI

    model = KerasModel()

    def classify(pil_img):
        if pil_img is None:
            return None, "Upload gambar dulu.", {}
        buf = io.BytesIO()
        pil_img.save(buf, format="PNG")
        hasil = model.predict.remote(buf.getvalue())
        top = max(hasil, key=hasil.get)
        kesimpulan = f"Ini **{top}** ({hasil[top]*100:.1f}%)"
        return pil_img, kesimpulan, hasil

    demo = gr.Interface(
        fn=classify,
        inputs=gr.Image(type="pil", label="Upload gambar"),
        outputs=[
            gr.Image(label="Gambar yang dianalisis"),
            gr.Markdown(label="Kesimpulan"),
            gr.Label(num_top_classes=5, label="Probabilitas"),
        ],
        title="Klasifikasi Fashion-MNIST",
        description="Upload foto pakaian/sepatu/tas, lalu klik Submit.",
        flagging_mode="never",
    )
    return gr.mount_gradio_app(app=FastAPI(), blocks=demo, path="/")