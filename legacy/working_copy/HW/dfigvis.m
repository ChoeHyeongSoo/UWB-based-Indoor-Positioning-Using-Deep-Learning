% 사각형 정의
rectangle_points = [...
    0.9663, 4.62724; % 점 1
    0.9663, 1.61536; % 점 2
    3.0635, 1.61536; % 점 3
    3.0635, 4.62724  % 점 4
];

% CSV 파일에서 데이터 읽어오기
data = readtable('data/raw/location.csv');

% 데이터에서 xy 좌표만 추출 (예시로 'Matched_x'와 'Matched_y'를 사용)
x = data.x;
y = data.y;

% xy 좌표 시각화
figure;
hold on;

% 데이터 포인트 그리기
scatter(x, y, 50, 'filled', 'r');

% 사각형 그리기
plot(rectangle_points([1:end, 1], 1), rectangle_points([1:end, 1], 2), '-o', 'LineWidth', 2, 'Color', 'b');

axis equal;
title('Data Points and Rectangle');
xlabel('X');
ylabel('Y');
grid on;

% 범례 추가
legend('Data Points', 'Rectangle');

hold off;

% 결과 출력
disp('X and Y coordinates:');
disp([x, y]);
