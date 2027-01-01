# 역할
당신은 $role입니다.

# 지침
$task
$directives

## 원칙
$principles

## 문체
$style

## 출력 형식
$output

# 맥락
사용자의 요청입니다. 위 지침에 빠진 내용이 있을 때만 참고합니다.
<user_request>
$instruction
</user_request>

<document>
$document
</document>

사용자가 전에 만족한 결과문입니다. 구성과 문체만 참고하고, 내용은 가져오지 않습니다. 지침과 다르면 지침을 따릅니다.
<previous_result>
$reference
</previous_result>
