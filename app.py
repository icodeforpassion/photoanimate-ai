import base64
import os
import urllib.request

import imageio
from dash import Dash, Input, Output, State, dcc, html
import dash_bootstrap_components as dbc
from skimage import img_as_ubyte

from demo import load_checkpoints, make_animation

UPLOAD_FOLDER = "data"
CHECKPOINT_PATH = "checkpoints/vox-cpk.pth.tar"
CHECKPOINT_URL = "https://www.dropbox.com/s/9w3a9w4cqm4f7xq/vox-cpk.pth.tar?dl=1"
CONFIG_PATH = "config/vox-256.yaml"
OUTPUT_PATH = "output.mp4"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs("checkpoints", exist_ok=True)


app = Dash(__name__, external_stylesheets=[dbc.themes.SANDSTONE])
server = app.server


def download_file(url: str, destination: str) -> None:
    if os.path.exists(destination):
        return
    os.makedirs(os.path.dirname(destination), exist_ok=True)
    try:
        with urllib.request.urlopen(url) as response, open(destination, "wb") as file:
            file.write(response.read())
    except Exception as exc:  # pragma: no cover - network failure reporting
        raise RuntimeError(f"Failed to download file from {url}: {exc}") from exc


def save_file(name: str, content: str) -> str:
    data = content.split(",", 1)[1]
    file_path = os.path.join(UPLOAD_FOLDER, name)
    with open(file_path, "wb") as file:
        file.write(base64.b64decode(data))
    return file_path


app.layout = dbc.Container(
    [
        html.H2("🎥 PhotoAnimate-AI"),
        html.P("Animate any still photo using AI."),
        dcc.Upload(
            id="upload-image",
            children=html.Div(["📸 Drag or click to upload photo"]),
            multiple=False,
            style={
                "border": "2px dashed gray",
                "padding": "20px",
                "margin-bottom": "15px",
                "textAlign": "center",
            },
        ),
        dcc.Upload(
            id="upload-video",
            children=html.Div(["🎞️ Drag or click to upload motion video"]),
            multiple=False,
            style={
                "border": "2px dashed gray",
                "padding": "20px",
                "margin-bottom": "15px",
                "textAlign": "center",
            },
        ),
        dbc.Button("Animate", id="run-btn", color="primary"),
        html.Div(id="status", style={"margin-top": "15px"}),
        html.Video(id="output-video", controls=True, style={"width": "100%", "margin-top": "15px"}),
    ]
)


@app.callback(
    Output("status", "children"),
    Output("output-video", "src"),
    Input("run-btn", "n_clicks"),
    State("upload-image", "filename"),
    State("upload-image", "contents"),
    State("upload-video", "filename"),
    State("upload-video", "contents"),
    prevent_initial_call=True,
)
def run_animation(_, image_name, image_data, video_name, video_data):
    if not image_data or not video_data:
        return "❌ Please upload both a photo and a video.", None

    image_path = save_file(image_name or "source.jpg", image_data)
    video_path = save_file(video_name or "driving.mp4", video_data)

    download_file(CHECKPOINT_URL, CHECKPOINT_PATH)

    generator, kp_detector = load_checkpoints(
        config_path=CONFIG_PATH,
        checkpoint_path=CHECKPOINT_PATH,
    )

    source_image = imageio.imread(image_path)
    driving_video = imageio.mimread(video_path, memtest=False)

    predictions = make_animation(
        source_image,
        driving_video,
        generator,
        kp_detector,
        relative=True,
    )

    imageio.mimsave(
        OUTPUT_PATH,
        [img_as_ubyte(frame) for frame in predictions],
        fps=30,
    )

    with open(OUTPUT_PATH, "rb") as output_file:
        encoded = base64.b64encode(output_file.read()).decode("utf-8")

    return "✅ Animation complete!", f"data:video/mp4;base64,{encoded}"


if __name__ == "__main__":
    app.run_server(debug=True)
