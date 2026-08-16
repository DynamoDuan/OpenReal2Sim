import gradio as gr

def image_click_callback(evt: gr.SelectData):
    x, y = evt.index
    return f"Clicked at coordinates: ({x}, {y})"

with gr.Blocks() as demo:
    image_input = gr.Image(label="Click on the image")
    output_text = gr.Textbox(label="Click Info")

    image_input.select(image_click_callback, inputs=[], outputs=output_text)

demo.launch()
