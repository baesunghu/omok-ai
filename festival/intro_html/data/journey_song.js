// 노래 설정: 「환희의 송가」 48인 CHIMERA 합창 (choir/chimera_choir.py 로 만든 음원)
// 이 파일을 지우면 journey.html 은 라일락 100인 기본값으로 돌아간다 (그때는 journey_lyrics.js 도 지울 것).
window.JOURNEY_SONG = {
  voices: 48,
  title: '환희의 송가 48인 합창',
  parts: [['여성 고음', '#F2A7C3'], ['여성 저음', '#C7B2E8'], ['남성 고음', '#8EC5F0'], ['남성 저음', '#9AD6A8']],
  choirLine: '48명의 합창단을 만들었다',
  techLine: '폐 · 성대 · 혀 · 입술을 물리 법칙대로 시뮬레이션해서(CHIMERA) 한 명씩 노래하게',
  credits: {
    intro: 'Music: L. v. Beethoven, 교향곡 9번 「환희의 송가」 · Text: F. Schiller, An die Freude',
    outro: 'Choir: CHIMERA vocal synth (J. Hodge, MIT) · 48 voices · 편곡 · 믹스: omok-ai',
  },
};
