CSS = """
.bmc-button {
    padding: 2px 5px;
    border-radius: 5px;
    background-color: #FF813F;
    color: white;
    box-shadow: 0px 1px 2px rgba(0, 0, 0, 0.3);
    text-decoration: none;
    display: inline-block;
    font-size: 20px;
    margin: 2px;
    cursor: pointer;
    -webkit-transition: background-color 0.3s ease;
    -ms-transition: background-color 0.3s ease;
    transition: background-color 0.3s ease;
}
.bmc-button:hover,
.bmc-button:active,
.bmc-button:focus {
    background-color: #FF5633;
}
.markdown {
    margin-bottom: 0;
    padding-bottom: 0;
}
.tabs {
    margin-top: 0;
    padding-top: 0;
}

#md_project a {
  color: black;
  text-decoration: none;
}
#md_project a:hover {
  text-decoration: underline;
}

/* Hide Gradio footer and all footer links */
footer {
    display: none !important;
}

.footer {
    display: none !important;
}

.gradio-footer {
    display: none !important;
}

/* Hide "Использовать через API" and "создано с помощью Gradio" links */
a[href*="gradio.app"],
a[href*="api"],
footer a {
    display: none !important;
}

/* Hide "Whisper-WebUI" title */
#md_project {
    display: none !important;
}

/* Realtime mic: hide Gradio StreamingBar (time_limit countdown strip). */
#mic_realtime .streaming-bar {
    display: none !important;
}

/* Realtime mic: hide leftover waveform / solid accent fill under Record. */
#mic_realtime .waveform,
#mic_realtime [data-testid^="waveform"],
#mic_realtime .wave-form,
#mic_realtime canvas {
    display: none !important;
    height: 0 !important;
}
"""

MARKDOWN = """
### [Whisper-WebUI](https://github.com/jhj0517/Whsiper-WebUI)
"""


NLLB_VRAM_TABLE = """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <style>
    table {
      border-collapse: collapse;
      width: 100%;
    }
    th, td {
      border: 1px solid #dddddd;
      text-align: left;
      padding: 8px;
    }
    th {
      background-color: #f2f2f2;
    }
  </style>
</head>
<body>

<details>
  <summary>Использование VRAM каждой моделью</summary>
  <table>
    <thead>
      <tr>
        <th>Модель</th>
        <th>VRAM</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td>nllb-200-3.3B</td>
        <td>~16GB</td>
      </tr>
      <tr>
        <td>nllb-200-1.3B</td>
        <td>~8GB</td>
      </tr>
      <tr>
        <td>nllb-200-distilled-600M</td>
        <td>~4GB</td>
      </tr>
    </tbody>
  </table>
  <p><strong>ВАЖНО! </strong>В таблице отражено лишь общее количество используемой VRAM моделью.</p>
</details>

</body>
</html>
"""
