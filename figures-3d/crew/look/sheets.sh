#!/bin/sh
# sh sheets.sh FILM OUTDIR      sheets with two pictures a second, and full-size pictures of the critical moments
F="$1"; O="$2"; mkdir -p "$O"; T="drawtext=fontfile='C\:/Windows/Fonts/arial.ttf':text='%{pts\:flt}':x=8:y=8:fontsize=26:fontcolor=white:box=1:boxcolor=black@0.5"
ffmpeg -v error -y -threads 4 -i "$F" -vf "fps=2,scale=640:360:flags=area,$T,tile=5x5" -q:v 3 "$O/s_%d.jpg"
g() { ffmpeg -v error -y -ss $1 -i "$F" -frames:v 1 -vf "crop=$2" -q:v 2 "$O/$3"; }
g 0.8 "1000:1000:300:40" a1.png; g 1.5 "1000:1000:300:40" a2.png; g 21.5 "1000:1000:500:40" a3.png; g 25.5 "1000:1000:500:40" a4.png
ffmpeg -v error -y -i "$O/a1.png" -i "$O/a2.png" -i "$O/a3.png" -i "$O/a4.png" -filter_complex "hstack=4" -q:v 2 "$O/near.jpg"
g 5.5 "620:1060:640:20" b1.png; g 10.2 "620:1060:640:20" b2.png; g 13.2 "620:1060:560:20" b3.png; g 15.7 "620:1060:640:20" b4.png; g 18.5 "620:1060:640:20" b5.png; g 28.8 "620:1060:640:20" b6.png; g 31.8 "620:1060:640:20" b7.png; g 37.2 "620:1060:640:20" b8.png
ffmpeg -v error -y -i "$O/b1.png" -i "$O/b2.png" -i "$O/b3.png" -i "$O/b4.png" -i "$O/b5.png" -i "$O/b6.png" -i "$O/b7.png" -i "$O/b8.png" -filter_complex "[0][1][2][3][4][5][6][7]xstack=inputs=8:layout=0_0|w0_0|w0+w1_0|w0+w1+w2_0|0_h0|w0_h0|w0+w1_h0|w0+w1+w2_h0" -q:v 2 "$O/body.jpg"
