# Chimera 즌다몬 음성 실험

공식 즌다몬 Normal의 음높이와 일본어 성우 음원에서 측정한 모음 공명으로 Chimera의 성대와 성도 비율을 조정했습니다. 말하기와 노래는 기존 Chimera 합성기로 48 kHz 모노 WAV를 생성합니다. 실행에는 공식 음원이나 VOICEVOX 엔진이 필요하지 않습니다.

공식 Normal과 같은 문장에 발음 시간과 음높이 궤적을 적용했을 때도 일부 발음이 음성 인식에서 다른 단어로 읽혔습니다. 공식 음성과의 동일성 및 사람 목소리 수준의 자연스러움은 확인되지 않았습니다.

## 실행

저장소 루트에서 Python 3.10 이상과 Rust를 사용합니다. 일본어 말하기와 한자 읽기에 OpenJTalk을 사용합니다. eSpeak NG는 그 외 여러 언어의 글을 국제음성기호(IPA)로 바꿉니다.

```sh
cargo build --locked --release -p chimera-cli
python -m pip install pyopenjtalk-plus phonemizer espeakng-loader
python tools/zundamon/zundamon.py speak --lang ko "안녕하세요, 즌다몬이에요." -o ko.wav
python tools/zundamon/zundamon.py speak --lang ja "こんにちは、ずんだもんなのだ。" -o ja.wav
python tools/zundamon/zundamon.py sing --lang ko "작은 별이 빛나요" -o song-ko.wav
python tools/zundamon/zundamon.py sing --lang ja "小さな星が光る" -o song-ja.wav
python tools/zundamon/zundamon.py speak --lang es "Hola, hoy vamos a cantar." -o es.wav
python tools/zundamon/zundamon.py sing --lang es "Canta conmigo." -o song-es.wav
```

한국어 한글 입력과 일본어 가나 가사에는 Python 패키지 설치 없이 기존 언어 규칙을 쓸 수 있습니다. 휴대용 Linux x86-64 실행 파일이 포함된 패키지에서는 Cargo 빌드 단계를 생략할 수 있습니다. 다른 플랫폼에서는 Rust로 빌드합니다.

`--lang`에 언어 코드를 지정하거나 `--lang ipa`로 발음 기호를 입력할 수 있습니다. 읽을 수 있는 언어의 범위는 OpenJTalk, eSpeak NG 및 Chimera가 구현한 발음에 따릅니다. Chimera가 구현하지 않은 IPA 기호나 발음 부호가 있으면 오류에 표시됩니다. `--allow-approximate-ipa`를 지정하면 이를 경고로 표시하고 지원되는 소리로 출력합니다. 임의 언어의 억양이나 발음 정확도는 보장되지 않습니다.

## 멜로디 지정

`sing`은 기본으로 짧은 데모 멜로디를 사용합니다. `--notes score.json`으로 템포와 MIDI 음표를 지정할 수 있습니다. 각 쌍은 음높이와 박자 길이이며, 음높이 0은 쉼표입니다. 한국어는 음절마다, 일본어는 모라(일본어의 발음 박자 단위)마다 한 음표를 씁니다. `--count`로 필요한 음표 수를 확인할 수 있습니다.

```json
{"bpm": 112, "notes": [[65, 1], [67, 1], [0, 0.5], [69, 2]]}
```

## 보정

`normal.json`에 성대, 성도, 모음 자세 및 운율 파라미터가 들어 있습니다. `formants.json`의 각 행은 해당 모음의 F1–F3 목표 주파수(Hz)입니다. 아래 명령으로 기존 Chimera 성도의 주파수 응답을 이용해 각 모음의 조음 자세를 다시 찾을 수 있습니다.

```sh
target/release/chimera calibrate voice tools/zundamon/normal.json tools/zundamon/formants.json /tmp/voice-fit.json
```

`aligned_score.py`는 로컬 VOICEVOX AudioQuery 또는 발음 시간과 음높이 데이터에서 Chimera용 발음 악보를 만듭니다. 한 문장을 맞춰 비교하거나 운율을 직접 제어할 때 사용합니다. 전달된 타이밍 예제는 같은 일본어 문장 전용입니다.

```sh
python tools/zundamon/aligned_score.py --help
target/release/chimera render voice aligned.json output.wav --profile tools/zundamon/normal.json
```

음성 참조 크레딧은 `VOICEVOX:ずんだもん` 및 `ずんだもん UTAU音源`입니다. 이 패키지에는 원본 음성 파일과 음성 모델 가중치가 들어 있지 않습니다. [Chimera 원본 저장소](https://github.com/jamesondh/chimera-vocal-synth) · [공식 VOICEVOX 이용 약관](https://www.zunko.jp/con_ongen_kiyaku.html) · [공식 UTAU 음원](https://www.zunko.jp/con_voice.html)
