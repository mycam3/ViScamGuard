# Nguồn dữ liệu thật / Real data source

`train.csv` và `test.csv` được sao chép nguyên vẹn từ:

- **Vietnamese SMS Dataset with Quality Assurance** — https://github.com/HaiNam25023332/vietnamese_sms_dataset
- Giấy phép / License: **Creative Commons Attribution 4.0 International (CC BY 4.0)**
- Nhãn: `0` = hợp lệ, `1` = rác/lừa đảo (spam or scam)
- Dữ liệu đã được nhóm tác giả ẩn danh bằng placeholder như `[MONEY]`, `[NUMBER]`, `[NAME]`.

Trích dẫn theo yêu cầu của nhóm tác giả (theo README của repo gốc):

```bibtex
@article{tuan2026vietnamese_sms_phishing,
  title={Vietnamese SMS Dataset with Quality Assurance},
  author={Tran, Nguyen Thai Tuan and Le, Hoang Khang and Nguyen, Minh Tai and Nguyen, Van Thang and Mai, Hoang Dinh},
  journal={IEEE Access},
  year={2026}
}
```

Không có thay đổi nào với nội dung tin nhắn. Việc loại trùng lặp (dedup) được thực hiện trong code (`scamguard/data.py`), không sửa file gốc.
