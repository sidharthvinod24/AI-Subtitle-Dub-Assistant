# AI-Subtitle-Dub-Assistant
A project where users can subtitle + dub their videos through open source models

# Steps Required to Build a AI Subtitle Dub Assistant

- Input should be either a mp4 video or a youtube link
- The video needs to split into 3 main files actual video only + person speaking + background audio
- The person speaking will be transcribed to the original language
- An SRT will be created based on whether the user wants to add subtitles for original video in orignal langauge
- Else the transcribed language goes through NLLB and a double check by a local LLM model for further fine tuning 
- Finally the subtitles can be generated and add on the video via moviepy
