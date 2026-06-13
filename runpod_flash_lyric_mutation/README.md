# Lyric Mutation Flash Worker

Deploy this directory, not the repository root:

```powershell
cd C:\Users\kingj\projects\olmo\open-instruct\runpod_flash_lyric_mutation
flash deploy --python-version 3.12
```

The worker runs command lists against `/workspace/open-instruct` by default. Keep
this directory intentionally small so RunPod Flash does not scan or import the
full `open-instruct` repository during deployment.
