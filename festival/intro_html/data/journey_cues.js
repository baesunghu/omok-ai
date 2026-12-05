// 라일락 구간 시작 시각(초). 노래를 들으며 맞춰 주세요: journey.html?audio=../lilac_choir_mix.wav&tap=1
// intro 전주 · verse1 1절 · pre1 1절 프리코러스 · chorus1 1절 후렴 · inter1 간주 · verse2 2절 · pre2 2절 프리코러스
// chorus2 2절 후렴 · bridge 브리지 · quiet 조용해지는 부분 · last 마지막 후렴 · outro 아웃트로 · end 곡 끝
// 아래 값은 임시값입니다. end 는 render_journey.py 가 음원 길이로 자동으로 덮어씁니다.
window.JOURNEY_CUES = {
 "intro": 0, "verse1": 14, "pre1": 40, "chorus1": 55, "inter1": 80, "verse2": 92, "pre2": 115,
 "chorus2": 128, "bridge": 155, "quiet": 180, "last": 195, "outro": 230, "end": 252
};
